# Makefile for ISRO YOLOv8n Docking Detection Engine
# Targets: host build (gcc) and optional hardware build (sparc-elf-gcc)

CC ?= gcc
CROSS_CC ?= sparc-elf-gcc

ROOT_DIR := $(CURDIR)
BUILD_DIR ?= $(ROOT_DIR)/build
HOST_BUILD_DIR := $(BUILD_DIR)/host
LEON3_BUILD_DIR := $(BUILD_DIR)/leon3
SRC_DIR := $(ROOT_DIR)/src
INC_DIR := $(ROOT_DIR)/include
EXAMPLE_DIR := $(ROOT_DIR)/examples
EXAMPLE_SRC := $(EXAMPLE_DIR)/accelerator_example.c

SRCS := $(wildcard $(SRC_DIR)/*.c)
HOST_OBJS := $(patsubst $(SRC_DIR)/%.c,$(HOST_BUILD_DIR)/%.o,$(SRCS))
LEON3_OBJS := $(patsubst $(SRC_DIR)/%.c,$(LEON3_BUILD_DIR)/%.o,$(SRCS))
HOST_ACCEL_EXAMPLE_OBJS := $(filter-out $(HOST_BUILD_DIR)/main_isro.o,$(HOST_OBJS))
LEON3_ACCEL_EXAMPLE_OBJS := $(filter-out $(LEON3_BUILD_DIR)/main_isro.o,$(LEON3_OBJS))

HOST_CPPFLAGS ?= -I$(INC_DIR)
HOST_CFLAGS ?= -O2 -std=c99 -Wall -Wextra -ffunction-sections -fdata-sections
HOST_LDFLAGS ?=
HOST_LIBS ?= -lm

LEON3_CPPFLAGS ?= -I$(INC_DIR) -DLEON3
LEON3_CFLAGS ?= -O2 -mcpu=v8 -std=c99 -Wall -Wextra -ffunction-sections -fdata-sections
LEON3_LDFLAGS ?=
LEON3_LIBS ?= -lm

CROSS_EXISTS := $(shell command -v $(CROSS_CC) 2>/dev/null)

all: host leon3

host: $(HOST_BUILD_DIR)/det_engine
$(HOST_BUILD_DIR)/det_engine: $(HOST_OBJS)
	$(CC) $(HOST_LDFLAGS) $^ -o $@ $(HOST_LIBS)

example: accel_example
accel_example: $(HOST_BUILD_DIR)/accel_example
$(HOST_BUILD_DIR)/accel_example: $(EXAMPLE_SRC) $(HOST_ACCEL_EXAMPLE_OBJS)
	$(CC) $(HOST_CPPFLAGS) $(HOST_CFLAGS) $< $(HOST_ACCEL_EXAMPLE_OBJS) -o $@ $(HOST_LDFLAGS) $(HOST_LIBS)

hardware: leon3

ifeq ($(strip $(CROSS_EXISTS)),)
leon3:
	@echo "Skipping Leon3 build because $(CROSS_CC) was not found."
else
leon3: $(LEON3_BUILD_DIR)/det_engine_leon3
$(LEON3_BUILD_DIR)/det_engine_leon3: $(LEON3_OBJS)
	$(CROSS_CC) $(LEON3_LDFLAGS) $^ -o $@ $(LEON3_LIBS)

leon3_example: $(LEON3_BUILD_DIR)/accel_example_leon3
$(LEON3_BUILD_DIR)/accel_example_leon3: $(EXAMPLE_SRC) $(LEON3_ACCEL_EXAMPLE_OBJS)
	$(CROSS_CC) $(LEON3_CPPFLAGS) $(LEON3_CFLAGS) $< $(LEON3_ACCEL_EXAMPLE_OBJS) -o $@ $(LEON3_LDFLAGS) $(LEON3_LIBS)
endif

$(HOST_BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(HOST_BUILD_DIR)
	$(CC) $(HOST_CPPFLAGS) $(HOST_CFLAGS) -MMD -MP -c $< -o $@

$(LEON3_BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(LEON3_BUILD_DIR)
	$(CROSS_CC) $(LEON3_CPPFLAGS) $(LEON3_CFLAGS) -MMD -MP -c $< -o $@

$(HOST_BUILD_DIR) $(LEON3_BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR) det_engine det_engine_leon3

-include $(HOST_OBJS:.o=.d)
-include $(LEON3_OBJS:.o=.d)

.PHONY: all host leon3 hardware example accel_example leon3_example clean
