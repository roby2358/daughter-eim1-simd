#include "daughter.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *random_prompt(void) {
    static const char *const prompts[] = {
        "今夜的月",     "春風吹過小橋", "誰在雨中唱歌", "秋葉落在窗前", "我夢見你",
        "山上又下雪了", "一葉小舟",     "遠處的燈火",   "昨夜花開",     "明年春天",
    };
    return prompts[rand() % (sizeof prompts / sizeof prompts[0])];
}

enum Action { GENERATE, COMPARE, INSPECT };

static void run_prompt(const char *prompt, enum Action action) {
    if (*prompt == '~')
        prompt++;
    char *text = malloc(strlen(prompt) + 2);
    if (!text)
        exit(1);
    text[0] = '~';
    strcpy(text + 1, prompt);
    if (action != GENERATE) {
        if (action == INSPECT)
            daughter_inspect(text, stdout);
        else
            daughter_compare(text, stdout);
        free(text);
        return;
    }
    fputs(prompt, stdout);
    daughter_generate(text, stdout);
    free(text);
    putchar('\n');
}

int main(int argc, char **argv) {
    daughter_init();
    if (argc == 2 && (!strcmp(argv[1], "--mode") || !strcmp(argv[1], "--compare"))) {
        fputs("Missing argument\n", stderr);
        return 2;
    }
    if (argc >= 3 && !strcmp(argv[1], "--mode")) {
        if (!daughter_mode(argv[2])) {
            fputs("Unknown mode\n", stderr);
            return 2;
        }
        argv += 2;
        argc -= 2;
    }
    if (argc == 3 && !strcmp(argv[1], "--compare")) {
        run_prompt(argv[2], COMPARE);
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "--check")) {
        for (int i = 2; i < argc; i++)
            if (daughter_check(argv[i], stdout))
                return 1;
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "--rollout")) {
        for (int i = 2; i < argc; i++)
            if (daughter_rollout(argv[i], stdin, stdout))
                return 1;
        return 0;
    }
    struct timespec now;
    timespec_get(&now, TIME_UTC);
    srand((unsigned)(now.tv_sec ^ now.tv_nsec));
    if (argc == 2) {
        run_prompt(*argv[1] ? argv[1] : random_prompt(), GENERATE);
        return 0;
    }
    if (argc != 1) {
        fputs("Usage: daughter [--mode NAME] [prompt] or daughter --compare PROMPT\n", stderr);
        return 1;
    }
    char *line = NULL;
    size_t size = 0;
    puts("Daughter · Enter a Chinese prompt, ~ for a new poem, or /help.");
    for (;;) {
        printf("> ");
        fflush(stdout);
        if (getline(&line, &size, stdin) < 0)
            break;
        line[strcspn(line, "\r\n")] = 0;
        if (!strcmp(line, "/quit"))
            break;
        if (!strcmp(line, "/help")) {
            puts("+ /mode exact|corrected|combined|discrete   Select attention mode");
            puts("+ /inspect PROMPT   Show discrete clause and theme rules");
            puts("+ /compare PROMPT   Compare next-character choices");
            puts("+ /groups   First-layer groups   /groups uniform   Recent-context groups");
            puts("+ /quit   Exit");
            continue;
        }
        if (!strcmp(line, "/groups") || !strcmp(line, "/groups uniform")) {
            daughter_groups(stdout, !strcmp(line, "/groups uniform"));
            continue;
        }
        if (!strncmp(line, "/mode ", 6)) {
            if (daughter_mode(line + 6))
                printf("+ Mode %s\n", line + 6);
            else
                puts("+ Type /help for available modes.");
            continue;
        }
        if (!strncmp(line, "/inspect ", 9)) {
            run_prompt(line + 9, INSPECT);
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
