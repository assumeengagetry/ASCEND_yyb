/* DHT11 读取器（Atlas 200 DK，GPIO0 = 40pin 第7脚 = sysfs gpio504）
 * 编译: gcc -O2 -o dht_read dht_read.c
 * 输出: 一行 JSON  {"ok":1,"rh":55.0,"t":25.0,...}
 * 失败: 一行 JSON  {"ok":0,"err":"...",...}
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>

#define GPIO_NUM 504
#define MAXEV 256

static long long now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000LL + ts.tv_nsec / 1000;
}

static int write_str(const char *path, const char *s) {
    int fd = open(path, O_WRONLY);
    if (fd < 0) return -1;
    int r = write(fd, s, strlen(s));
    close(fd);
    return r;
}

int main(void) {
    char dir_path[64], val_path[64];
    snprintf(dir_path, sizeof dir_path, "/sys/class/gpio/gpio%d/direction", GPIO_NUM);
    snprintf(val_path, sizeof val_path, "/sys/class/gpio/gpio%d/value", GPIO_NUM);

    if (access(dir_path, W_OK) != 0) {
        printf("{\"ok\":0,\"err\":\"no permission on gpio%d (需要 chown 或 export)\"}\n", GPIO_NUM);
        return 1;
    }
    if (write_str(dir_path, "low") < 0) { printf("{\"ok\":0,\"err\":\"set direction low failed\"}\n"); return 1; }
    struct timespec ts = {0, 20 * 1000 * 1000};
    nanosleep(&ts, NULL);            /* 起始信号 >=18ms */
    if (write_str(dir_path, "in") < 0) { printf("{\"ok\":0,\"err\":\"set direction in failed\"}\n"); return 1; }

    int fd = open(val_path, O_RDONLY);
    if (fd < 0) { printf("{\"ok\":0,\"err\":\"open value failed\"}\n"); return 1; }

    long long t[MAXEV]; int lv[MAXEV]; int n = 0;
    char buf[8];
    long long start = now_us(), deadline = start + 6000;  /* 最多采样 6ms */
    int prev = -1;
    while (now_us() < deadline && n < MAXEV) {
        if (pread(fd, buf, 1, 0) != 1) continue;
        int v = (buf[0] == '1');
        long long tnow = now_us();
        if (v != prev) { t[n] = tnow; lv[n] = v; n++; prev = v; }
    }
    close(fd);
    /* 结束后恢复输入上拉状态 */
    if (n < 4) { printf("{\"ok\":0,\"err\":\"no edges captured\",\"events\":%d}\n", n); return 1; }

    /* 事件 -> 电平段 */
    long long seg[MAXEV]; int seglv[MAXEV]; int m = 0;
    for (int i = 0; i < n - 1; i++) { seg[m] = t[i+1] - t[i]; seglv[m] = lv[i]; m++; }
    seg[m] = now_us() - t[n-1]; seglv[m] = lv[n-1]; m++;

    /* 应答脉冲：应答高电平约 80us，找到它之后紧接 40 个数据位 */
    int k = -1;
    for (int i = 1; i + 81 < m; i++)
        if (seglv[i - 1] == 0 && seglv[i] == 1 &&
            seg[i - 1] >= 35 && seg[i - 1] <= 120 &&
            seg[i] >= 60 && seg[i] <= 125) { k = i; break; }
    if (k < 0) {
        printf("{\"ok\":0,\"err\":\"no DHT response (check wiring/pull-up)\",\"events\":%d,\"m\":%d,\"segs\":[", n, m);
        for (int i = 0; i < m && i < 12; i++) printf("%s[%d,%lld]", i ? "," : "", seglv[i], seg[i]);
        printf("]}\n");
        return 1;
    }

    /* 40 位：每位的低段固定，高段时长区分 0/1 */
    unsigned char data[5] = {0};
    char bits[41]; int bi = 0;
    long long hmin = 100000, hmax = 0;
    int idx = k + 1;  /* k=应答高电平，其后即数据位起始低电平 */
    for (int b = 0; b < 40; b++) {
        if (idx + 1 >= m) break;
        long long low = seg[idx], high = seg[idx+1];
        if (seglv[idx] != 0 || seglv[idx+1] != 1 || low < 25 || low > 100 ||
            high < 10 || high > 110) break;
        if (high < hmin) hmin = high;
        if (high > hmax) hmax = high;
        bits[b] = (high > 45) ? '1' : '0';
        idx += 2;
        bi = b + 1;
    }
    bits[bi] = 0;
    if (bi < 40) { printf("{\"ok\":0,\"err\":\"incomplete bits\",\"got\":%d,\"events\":%d}\n", bi, n); return 1; }

    for (int i = 0; i < 40; i++) if (bits[i] == '1') data[i / 8] |= (1 << (7 - (i % 8)));
    unsigned char sum = (data[0] + data[1] + data[2] + data[3]) & 0xFF;
    if (sum != data[4] || !(data[0] | data[1] | data[2] | data[3]) ||
        data[1] > 9 || (data[3] & 0x7f) > 9) {
        puts("{\"ok\":0,\"err\":\"invalid DHT11 frame\"}");
        return 1;
    }
    double humidity = data[0] + data[1] / 10.0;
    double temperature = data[2] + (data[3] & 0x7f) / 10.0;
    if (data[3] & 0x80) temperature = -temperature;
    printf("{\"ok\":1,\"rh\":%.1f,\"t\":%.1f,\"hmin\":%lld,\"hmax\":%lld}\n",
           humidity, temperature, hmin, hmax);
    return 0;
}
