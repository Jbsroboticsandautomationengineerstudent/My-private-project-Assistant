// cap_triumviratus_entry.cpp — In-process Triumviratus for ChessAssistantPro
// Same pattern as cap_sf19_entry.cpp: build script renames main() ->
// cap_triumviratus_main() in Triumviratus source/main.cpp.
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <iostream>

extern int cap_triumviratus_main(int argc, char *argv[]);

extern "C" __attribute__((visibility("default")))
void cap_triumviratus_run(int in_fd, int out_fd) {
    int saved_in  = dup(STDIN_FILENO);
    int saved_out = dup(STDOUT_FILENO);
    dup2(in_fd, STDIN_FILENO);
    dup2(out_fd, STDOUT_FILENO);
    close(in_fd);
    close(out_fd);

    clearerr(stdin);
    clearerr(stdout);
    std::cin.clear();
    std::cout.clear();

    char *args[] = {(char *)"triumviratus", nullptr};
    cap_triumviratus_main(1, args);

    dup2(saved_in, STDIN_FILENO);
    dup2(saved_out, STDOUT_FILENO);
    close(saved_in);
    close(saved_out);
}
