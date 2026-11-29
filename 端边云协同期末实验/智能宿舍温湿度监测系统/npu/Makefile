CANN ?= /usr/local/Ascend/ascend-toolkit/latest
ACL_LIB ?= $(CANN)/runtime/lib64
CXX ?= g++
CXXFLAGS ?= -O2 -Wall -Wextra

acl_filter: acl_filter.cpp Makefile
	$(CXX) $(CXXFLAGS) -std=c++11 -I$(CANN)/include -L$(ACL_LIB) \
		-Wl,-rpath,$(ACL_LIB) -Wl,-rpath-link,$(ACL_LIB) $< -lascendcl -o $@
