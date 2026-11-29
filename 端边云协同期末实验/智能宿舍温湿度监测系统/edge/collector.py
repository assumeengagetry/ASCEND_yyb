#!/usr/bin/env python3
"""Collect DHT11 samples on the Atlas and publish them to Huawei Cloud IoTDA."""

import argparse
import csv
import datetime
import fcntl
import hmac
import json
import logging
import math
import os
import signal
import sqlite3
import ssl
import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path


UTC = datetime.timezone.utc
CSV_HEADER = ("timestamp", "temperature_c", "humidity_pct")
SERVICE_ID = "DormEnvironment"
LOGGER = logging.getLogger("dorm-environment")


def read_sensor(reader):
    result = subprocess.run(
        [str(reader.resolve())],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=5,
    )
    try:
        payload = json.loads(result.stdout)
        if result.returncode or not payload.get("ok"):
            raise ValueError(payload.get("err", "sensor reader rejected the frame"))
        temperature = float(payload["t"])
        humidity = float(payload["rh"])
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("malformed sensor payload") from exc
    if not (-20 <= temperature <= 60 and 0 <= humidity <= 100):
        raise ValueError("sensor reading outside accepted DHT11 bounds")
    return temperature, humidity


def open_database(path):
    return sqlite3.connect(str(path), timeout=10)


def initialize_database(connection):
    connection.execute("PRAGMA journal_mode = WAL")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY,
            timestamp TEXT NOT NULL,
            temperature_c REAL NOT NULL,
            humidity_pct REAL NOT NULL,
            acknowledged_at TEXT
        );
        CREATE INDEX IF NOT EXISTS readings_pending ON readings(id)
            WHERE acknowledged_at IS NULL;
    """)


def rebuild_csv(connection, path):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_HEADER)
        writer.writerows(connection.execute(
            "SELECT timestamp, temperature_c, humidity_pct FROM readings ORDER BY id"
        ))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def collect(connection, path, reader, interval, stop):
    failures = 0
    next_failure_log = 0
    logged_first_sample = False
    while not stop.is_set():
        started = time.monotonic()
        try:
            temperature, humidity = read_sensor(reader)
        except (ValueError, subprocess.TimeoutExpired) as exc:
            failures += 1
            if started >= next_failure_log:
                LOGGER.warning("DHT11 read failed (%d consecutive): %s", failures, exc)
                next_failure_log = started + 60
        else:
            sample = (datetime.datetime.now(UTC).isoformat(timespec="microseconds"),
                      temperature, humidity)
            with connection:
                connection.execute(
                    "INSERT INTO readings(timestamp, temperature_c, humidity_pct) VALUES (?, ?, ?)",
                    sample,
                )
            with path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(sample)
            if not logged_first_sample:
                LOGGER.info("First DHT11 sample saved: %.1f °C, %.1f %%RH", temperature, humidity)
                logged_first_sample = True
            if failures:
                LOGGER.info("DHT11 read restored after %d failed attempts", failures)
                failures = 0
                next_failure_log = 0
        stop.wait(max(0, interval - (time.monotonic() - started)))


def connect_iotda(mqtt, host, port, device_id, secret, context, stop):
    timestamp = datetime.datetime.now(UTC).strftime("%Y%m%d%H")
    password = hmac.new(timestamp.encode("ascii"), secret.encode("utf-8"), "sha256").hexdigest()
    client = mqtt.Client(
        client_id="{}_0_0_{}".format(device_id, timestamp),
        clean_session=True,
        protocol=mqtt.MQTTv311,
    )
    client.username_pw_set(device_id, password)
    client.tls_set_context(context)
    result = []

    def receive_connack(_client, _userdata, _flags, code):
        result.append(code)

    client.on_connect = receive_connack
    try:
        code = client.connect(host, port, keepalive=60)
        if code != mqtt.MQTT_ERR_SUCCESS:
            raise OSError(mqtt.error_string(code))
        poll_until(mqtt, client, lambda: result, stop, "CONNACK")
        if result[0] != 0:
            raise OSError("IoTDA rejected CONNECT: {}".format(mqtt.connack_string(result[0])))
        return client
    except OSError:
        client.disconnect()
        raise


def poll_until(mqtt, client, condition, stop, operation):
    deadline = time.monotonic() + 15
    while not condition():
        if stop.is_set():
            raise InterruptedError("collector stopping")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("IoTDA {} timed out".format(operation))
        code = client.loop(timeout=min(0.5, remaining))
        if code != mqtt.MQTT_ERR_SUCCESS:
            if condition():
                return
            raise OSError(mqtt.error_string(code))


def send_pending(mqtt, client, connection, topic, stop):
    confirmed = 0
    while not stop.is_set():
        row = connection.execute(
            "SELECT id, timestamp, temperature_c, humidity_pct FROM readings "
            "WHERE acknowledged_at IS NULL ORDER BY id LIMIT 1"
        ).fetchone()
        if row is None:
            code = client.loop(timeout=0.5)
            if code != mqtt.MQTT_ERR_SUCCESS:
                raise OSError(mqtt.error_string(code))
            continue
        sample_id, stamp, temperature, humidity = row
        sampled = datetime.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S.%f+00:00")
        payload = {"services": [{
            "service_id": SERVICE_ID,
            "event_time": sampled.strftime("%Y%m%dT%H%M%SZ"),
            "properties": {"temperature_c": temperature, "humidity_pct": humidity},
        }]}
        next_publish = time.monotonic() + 1
        info = client.publish(topic, json.dumps(payload, separators=(",", ":")), qos=1)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise OSError(mqtt.error_string(info.rc))
        poll_until(mqtt, client, info.is_published, stop, "PUBACK")
        with connection:
            connection.execute(
                "UPDATE readings SET acknowledged_at = ? WHERE id = ?",
                (datetime.datetime.now(UTC).isoformat(), sample_id),
            )
        confirmed += 1
        if confirmed == 1 or confirmed % 100 == 0:
            LOGGER.info("IoTDA MQTT PUBACK for sample %d", sample_id)
        # Keep backlog replay within one publish per second.
        stop.wait(max(0, next_publish - time.monotonic()))


def upload(database, settings, stop):
    try:
        import paho.mqtt.client as mqtt
        context = ssl.create_default_context(cafile=settings["ca_file"])
    except (ImportError, OSError) as exc:
        LOGGER.error("IoTDA uploader unavailable. Local sampling continues: %s", exc)
        return
    topic = "$oc/devices/{}/sys/properties/report".format(settings["device_id"])
    backoff = 2
    with closing(open_database(database)) as connection:
        while not stop.is_set():
            client = None
            connected_at = None
            try:
                client = connect_iotda(
                    mqtt, settings["host"], settings["port"], settings["device_id"],
                    settings["secret"], context, stop,
                )
                connected_at = time.monotonic()
                LOGGER.info("Connected to Huawei Cloud IoTDA at %s", settings["host"])
                send_pending(mqtt, client, connection, topic, stop)
            except (OSError, RuntimeError, sqlite3.Error) as exc:
                if connected_at is not None and time.monotonic() - connected_at >= 60:
                    backoff = 2
                if not stop.is_set():
                    LOGGER.warning("IoTDA upload paused for %d s: %s", backoff, exc)
            finally:
                if client is not None:
                    client.disconnect()
            stop.wait(backoff)
            backoff = min(60, 2 * backoff)


def iotda_settings():
    host = os.getenv("IOTDA_HOST", "").strip()
    device_id = os.getenv("IOTDA_DEVICE_ID", "").strip()
    secret = os.getenv("IOTDA_DEVICE_SECRET", "")
    if not (host and device_id and secret):
        LOGGER.info("Local collection enabled. IoTDA credentials are not configured.")
        return None
    try:
        port = int(os.getenv("IOTDA_PORT", "8883"))
        if not 1 <= port <= 65535:
            raise ValueError("outside TCP port range")
    except ValueError:
        LOGGER.error("Invalid IOTDA_PORT. Local sampling continues.")
        return None
    return {
        "host": host,
        "port": port,
        "device_id": device_id,
        "secret": secret,
        "ca_file": os.getenv("IOTDA_CA_FILE") or None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=Path(__file__).with_name("dht_read"))
    parser.add_argument("--state-dir", type=Path, default=Path("/var/lib/dorm-environment"))
    parser.add_argument("--interval", type=float, default=12, help="sampling interval in seconds")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 2:
        parser.error("--interval must be at least 2 seconds")
    if not args.reader.is_file() or not os.access(str(args.reader), os.X_OK):
        parser.error("--reader must point to an executable DHT11 reader")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    args.state_dir.mkdir(parents=True, exist_ok=True)
    database = args.state_dir / "readings.sqlite3"
    csv_path = args.state_dir / "readings.csv"
    with (args.state_dir / "collector.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("a collector already owns this state directory")
        with closing(open_database(database)) as connection:
            initialize_database(connection)
            rebuild_csv(connection, csv_path)
            settings = iotda_settings()
            worker = None
            if settings is not None:
                worker = threading.Thread(
                    target=upload, args=(database, settings, stop), daemon=True,
                )
                worker.start()
            try:
                collect(connection, csv_path, args.reader, args.interval, stop)
            finally:
                stop.set()
                if worker is not None:
                    worker.join(timeout=6)


if __name__ == "__main__":
    main()
