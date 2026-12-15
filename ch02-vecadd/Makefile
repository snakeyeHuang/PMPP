NVCC      = nvcc
NVCCFLAGS = -arch=native -O3 $(EXTRA)
TARGET    = vecadd
SRCS      = vecadd.cu

all: $(TARGET)

$(TARGET): $(SRCS) timer.h
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
