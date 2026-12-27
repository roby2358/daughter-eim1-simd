#include "daughter.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <limits.h>
#include <math.h>

static int length = 80;
static double temperature = 0.85;

static int valid_utf8(const char *text) {
    const unsigned char *p = (const unsigned char *)text;
    while (*p) {
        unsigned c = *p++;
        if (c < 128)
            continue;
        if (c < 0xc2 || c > 0xf4)
            return 0;
        int count = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        unsigned code = c & (0x3f >> count);
        for (int i = 0; i < count; i++) {
            if ((*p & 0xc0) != 0x80)
                return 0;
            code = (code << 6) | (*p++ & 0x3f);
        }
        if ((count == 2 && code < 0x800) || (count == 3 && code < 0x10000) ||
            (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff)
            return 0;
    }
    return 1;
}

static const char *random_prompt(void) {
    static const char *const prompts[] = {
        "今夜的月",     "春風吹過小橋", "誰在雨中唱歌", "秋葉落在窗前", "我夢見你",
        "山上又下雪了", "一葉小舟",     "遠處的燈火",   "昨夜花開",     "明年春天",
    };
    return prompts[rand() % (sizeof prompts / sizeof prompts[0])];
}

enum Action { GENERATE, COMPARE, INSPECT, LEDGER, ABLATE, FF, AXES, SWAP, SOUND, RELAY };

static void run_prompt(const char *prompt, enum Action action) {
    if (*prompt == '~')
        prompt++;
    char *text = malloc(strlen(prompt) + 2);
    if (!text)
        exit(1);
    text[0] = '~';
    strcpy(text + 1, prompt);
    static void (*const report[])(const char *, FILE *) = {
        [COMPARE] = daughter_compare, [INSPECT] = daughter_inspect, [ABLATE] = daughter_ablate,
        [LEDGER] = daughter_ledger, [FF] = daughter_ff, [SWAP] = daughter_swap, [SOUND] = daughter_sound,
        [RELAY] = daughter_relay
    };
    if (action == AXES) {
        daughter_axes(text, stdout, 0);
    } else if (action == GENERATE) {
        fputs(prompt, stdout);
        daughter_generate(text, stdout, length, temperature);
        putchar('\n');
    } else {
        report[action](text, stdout);
    }
    free(text);
}

// Reuse the space preceding the prompt for the start marker.
static void run_remainder(char *separator, int count) {
    *separator = '~';
    const char *prompt = separator[1] == '~' ? separator + 1 : separator;
    daughter_remainder(prompt, stdout, count);
}

static void run_unit(char *args) {
    char *tail;
    long layer = strtol(args, &tail, 10);
    if (tail == args || *tail != ' ' || layer < 0 || layer > 1)
        goto invalid;
    args = tail + 1;
    long unit = strtol(args, &tail, 10);
    if (tail == args || *tail != ' ' || !tail[1] || unit < 0 || unit >= 128)
        goto invalid;
    // Reuse the separator for the initial marker.
    *tail = '~';
    daughter_unit(tail[1] == '~' ? tail + 1 : tail, stdout, (int)layer, (int)unit);
    return;
invalid:
    puts("+ Usage /unit LAYER UNIT PROMPT (layers 0–1, units 0–127)");
}

static int usage(void) {
    fputs("Usage: daughter [--mode NAME] [--length N] [--temperature T] [--seed N] "
          "[prompt | --compare PROMPT | --ablate PROMPT]\n", stderr);
    return 2;
}

int main(int argc, char **argv) {
    struct timespec now;
    timespec_get(&now, TIME_UTC);
    unsigned seed = (unsigned)(now.tv_sec ^ now.tv_nsec);
    for (int i = 1; i < argc; i++)
        if (!valid_utf8(argv[i])) {
            fputs("Invalid UTF-8\n", stderr);
            return 2;
        }
    while (argc > 1 && !strncmp(argv[1], "--", 2)) {
        const char *opt = argv[1];
        if (argc < 3)
            return usage();
        const char *value = argv[2];
        char *end;
        errno = 0;
        if (!strcmp(opt, "--mode")) {
            if (!daughter_mode(value))
                return usage();
        } else if (!strcmp(opt, "--temperature")) {
            temperature = strtod(value, &end);
            if (errno || *end || !isfinite(temperature) || temperature <= 0)
                return usage();
        } else if (!strcmp(opt, "--length") || !strcmp(opt, "--seed")) {
            unsigned long number = strtoul(value, &end, 10);
            if (errno || *end || *value < '0' || *value > '9' || number > UINT_MAX)
                return usage();
            if (!strcmp(opt, "--seed"))
                seed = number;
            else if (number <= INT_MAX)
                length = number;
            else
                return usage();
        } else {
            break;
        }
        argv += 2;
        argc -= 2;
    }
    daughter_init();
    srand(seed);
    if (argc == 3 && (!strcmp(argv[1], "--compare") || !strcmp(argv[1], "--ablate"))) {
        run_prompt(argv[2], !strcmp(argv[1], "--compare") ? COMPARE : ABLATE);
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "--write-rows")) {
        for (int i = 2; i < argc; i++)
            daughter_write_rows(argv[i], stdout);
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "--axis-rows")) {
        for (int i = 2; i < argc; i++)
            daughter_axes(argv[i], stdout, 1);
        return 0;
    }
    if (argc >= 3 && (!strcmp(argv[1], "--check") || !strcmp(argv[1], "--check-steps"))) {
        for (int i = 2; i < argc; i++)
            if (daughter_check(argv[i], stdout, !strcmp(argv[1], "--check-steps")))
                return 1;
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "--rollout")) {
        for (int i = 2; i < argc; i++)
            if (daughter_rollout(argv[i], stdin, stdout))
                return 1;
        return 0;
    }
    if (argc == 2) {
        run_prompt(*argv[1] ? argv[1] : random_prompt(), GENERATE);
        return 0;
    }
    if (argc != 1)
        return usage();
    char *line = NULL;
    size_t size = 0;
    puts("Daughter · Enter a Chinese prompt, ~ for a new poem, or /help.");
    for (;;) {
        printf("> ");
        fflush(stdout);
        ssize_t bytes = getline(&line, &size, stdin);
        if (bytes < 0)
            break;
        if (memchr(line, 0, bytes) || !valid_utf8(line)) {
            puts("+ Invalid UTF-8 or embedded NUL.");
            continue;
        }
        line[strcspn(line, "\r\n")] = 0;
        if (!strcmp(line, "/quit"))
            break;
        if (!strcmp(line, "/help")) {
            puts("+ /mode exact|corrected|intertwined|discrete   Select strategy (default intertwined)");
            puts("+ /ff PROMPT   Compare exact and discrete feed-forward activations");
            puts("+ /unit LAYER UNIT PROMPT   Inspect a neuron and its output neighbors");
            puts("+ /swap PROMPT   Exchange recognition and expression for L1 units 58 and 123");
            puts("+ /relay PROMPT     Trace four exact routes through the last three characters");
            puts("+ /sound PROMPT     Exact scores with and without the last 32 output descriptors");
            puts("+ /ledger PROMPT    Trace discrete candidate probabilities");
            puts("+ /axes PROMPT      Remove each intertwined pointer direction");
            puts("+ /inspect PROMPT   Show discrete clause and theme rules");
            puts("+ /ablate PROMPT   Isolate pointer and decoder changes");
            puts("+ /remainder PROMPT   Decompose second attention write error");
            puts("+ /restore N PROMPT   Restore 1-64 discarded directions by write energy");
            puts("+ /compare PROMPT   Compare next-character choices");
            puts("+ /descriptors CHAR|ROW   Descriptor memberships, nearest neighbors or a row");
            puts("+ /groups   First-layer groups   /groups uniform   Recent-context groups");
            puts("+ /quit   Exit");
            continue;
        }
        if (!strcmp(line, "/groups") || !strcmp(line, "/groups uniform")) {
            daughter_groups(stdout, !strcmp(line, "/groups uniform"));
            continue;
        }
        if (!strncmp(line, "/descriptors ", 13)) {
            daughter_descriptors(stdout, line + 13);
            continue;
        }
        if (!strncmp(line, "/mode ", 6)) {
            if (daughter_mode(line + 6))
                printf("+ Mode %s\n", line + 6);
            else
                puts("+ Type /help for available modes.");
            continue;
        }
        if (!strncmp(line, "/ff ", 4)) {
            run_prompt(line + 4, FF);
            continue;
        }
        if (!strncmp(line, "/unit ", 6)) {
            run_unit(line + 6);
            continue;
        }
        if (!strncmp(line, "/swap ", 6)) {
            run_prompt(line + 6, SWAP);
            continue;
        }
        if (!strncmp(line, "/relay ", 7)) {
            run_prompt(line + 7, RELAY);
            continue;
        }
        if (!strncmp(line, "/sound ", 7)) {
            run_prompt(line + 7, SOUND);
            continue;
        }
        if (!strncmp(line, "/ledger ", 8)) {
            run_prompt(line + 8, LEDGER);
            continue;
        }
        if (!strncmp(line, "/axes ", 6)) {
            run_prompt(line + 6, AXES);
            continue;
        }
        if (!strncmp(line, "/inspect ", 9)) {
            run_prompt(line + 9, INSPECT);
            continue;
        }
        if (!strncmp(line, "/ablate ", 8)) {
            run_prompt(line + 8, ABLATE);
            continue;
        }
        if (!strncmp(line, "/remainder ", 11) && line[11]) {
            run_remainder(line + 10, 0);
            continue;
        }
        if (!strncmp(line, "/restore ", 9)) {
            char *tail;
            long count = strtol(line + 9, &tail, 10);
            if (count < 1 || count > 64 || *tail != ' ' || !tail[1]) {
                puts("+ Usage /restore N PROMPT (1-64)");
                continue;
            }
            run_remainder(tail, (int)count);
            continue;
        }
        if (!strncmp(line, "/compare ", 9)) {
            run_prompt(line + 9, COMPARE);
            continue;
        }
        if (*line == '/') {
            puts("+ Unknown command. Type /help.");
            continue;
        }
        if (*line) {
            printf("+ ");
            run_prompt(line, GENERATE);
        }
    }
    free(line);
    return 0;
}
