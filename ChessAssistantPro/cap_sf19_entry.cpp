// cap_sf19_entry.cpp — In-process Stockfish 19 for ChessAssistantPro
// Compiled inside the Stockfish source tree and archived into libcap_sf19.a.
// The build script renames main() -> cap_sf19_main() in Stockfish's main.cpp
// so we can call the full init+UCI sequence without symbol collision.
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <iostream>

extern int cap_sf19_main(int argc, char *argv[]);

extern "C" __attribute__((visibility("default")))
void cap_sf19_run(int in_fd, int out_fd) {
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

    char *args[] = {(char *)"stockfish19", nullptr};
    cap_sf19_main(1, args);

    dup2(saved_in, STDIN_FILENO);
    dup2(saved_out, STDOUT_FILENO);
    close(saved_in);
    close(saved_out);
}
