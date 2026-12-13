/* JB18.exe - starts JerichBrylle 18 (jerichbrylle18.py next to this file) for chess GUIs
   that only accept .exe engines. Standard input/output are passed straight through (UCI). */
#include <windows.h>
#include <stdio.h>
#include <string.h>

static HANDLE errlog = INVALID_HANDLE_VALUE;

/* quiet=1: helper step (package check/install) - no UCI traffic, all output goes to the log */
static int run(const char *cmd, const char *dir, DWORD *code, int quiet) {
    STARTUPINFOA si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof si); si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    HANDLE nul = INVALID_HANDLE_VALUE;
    if (quiet) {
        SECURITY_ATTRIBUTES sa = {sizeof(SECURITY_ATTRIBUTES), NULL, TRUE};
        nul = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    }
    si.hStdInput = quiet ? nul : GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = quiet ? errlog : GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = errlog != INVALID_HANDLE_VALUE ? errlog : GetStdHandle(STD_ERROR_HANDLE);
    char buf[4 * MAX_PATH];
    strncpy(buf, cmd, sizeof buf - 1); buf[sizeof buf - 1] = 0;
    if (!CreateProcessA(NULL, buf, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, dir, &si, &pi)) {
        if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
        return 0;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    GetExitCodeProcess(pi.hProcess, code);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    return 1;
}

int main(void) {
    char dir[MAX_PATH], cmd[4 * MAX_PATH];
    GetModuleFileNameA(NULL, dir, MAX_PATH);
    char *s = strrchr(dir, '\\');
    if (s) *s = 0;
    DWORD code = 1;
    char lp[MAX_PATH + 32];
    snprintf(lp, sizeof lp, "%s\\jb18_error.log", dir);
    SECURITY_ATTRIBUTES sa = {sizeof(SECURITY_ATTRIBUTES), NULL, TRUE};  /* inheritable: Python errors land here */
    errlog = CreateFileA(lp, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL, NULL);
    /* portable package: a bundled Python next to the launcher needs no install and no internet */
    char bundled[MAX_PATH + 32];
    snprintf(bundled, sizeof bundled, "%s\\python\\python.exe", dir);
    if (GetFileAttributesA(bundled) != INVALID_FILE_ATTRIBUTES) {
        snprintf(cmd, sizeof cmd, "\"%s\" -E -s \"%s\\jerichbrylle18.py\"", bundled, dir);
        if (run(cmd, dir, &code, 0)) return (int)code;
    }
    const char *pys[2] = {"py -3", "python"};
    for (int i = 0; i < 2; i++) {
        /* first run on a new PC: make sure python-chess and numpy are there */
        snprintf(cmd, sizeof cmd, "%s -c \"import chess, numpy\"", pys[i]);
        if (!run(cmd, dir, &code, 1)) continue;
        if (code != 0) {
            snprintf(cmd, sizeof cmd, "%s -m pip install --user --disable-pip-version-check chess numpy", pys[i]);
            run(cmd, dir, &code, 1);
        }
        snprintf(cmd, sizeof cmd, "%s \"%s\\jerichbrylle18.py\"", pys[i], dir);
        if (run(cmd, dir, &code, 0)) return (int)code;
    }
    fprintf(stderr, "JB18: Python was not found (install Python 3 and: pip install chess numpy)\n");
    return 1;
}
