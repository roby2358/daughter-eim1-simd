// Only the test binary records internal states. Reuse the exact production path.
#define EXACT_CAPTURE(row, count) fwrite(row, sizeof(double), count, stdout)
#include "daughter.c"

int main(int argc, char **argv) {
    daughter_init();
    daughter_mode("exact");
    for (int i = 1; i < argc; i++)
        forward(encode(argv[i], 0), 0);
    return ferror(stdout);
}
