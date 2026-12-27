// Only the test binary records internal states. Reuse the exact production path.
#define EXACT_CAPTURE(row, count) fwrite(row, sizeof(double), count, stdout)
static int skipped, invalid;
#define VERIFY_SKIP(state, weights) do { \
    skipped++; \
    if (!(dot(state, weights) <= 0)) invalid++; \
} while (0)
#include "daughter.c"

int main(int argc, char **argv) {
    daughter_init();
    daughter_mode("exact");
    for (int i = 1; i < argc; i++)
        forward(encode(argv[i], 0), 0);
    fprintf(stderr, "Checked %d early exits, %d invalid\n", skipped, invalid);
    return ferror(stdout) || !skipped || invalid;
}
