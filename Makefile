ifeq ($(OPTLEVEL),)
OPTLEVEL := O2
endif

CC=mpic++  # for when we have MPI
# CC=g++  # Change this to the compiler of your choice
CFLAGS=-Wall -Winline -std=c++23 -$(OPTLEVEL) -flto -lm -fopenmp
SRC_DIR = src
OBJ_DIR = obj
BUILD_DIR = build
SRC := $(wildcard $(SRC_DIR)/*.cpp)
OBJ := $(SRC:$(SRC_DIR)/%.cpp=$(OBJ_DIR)/%.o)
TARGET := $(SRC:$(SRC_DIR)/%.cpp=$(BUILD_DIR)/%)

all: $(TARGET)

$(BUILD_DIR)/%: $(OBJ_DIR)/%.o | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

$(OBJ_DIR):
	mkdir -p $@

clean:
	if [ -d "$(OBJ_DIR)" ]; then \
		rm -r $(OBJ_DIR); \
	fi
	if [ -d "$(BUILD_DIR)" ]; then \
		rm -r $(BUILD_DIR); \
	fi
