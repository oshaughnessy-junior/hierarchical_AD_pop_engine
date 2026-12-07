"""Run a list of shell commands with bounded concurrency, logging start/finish.

    queue9d.py JOBS_FILE LOG [--slots N]
JOBS_FILE: one command per line ('#' comments). Each job's stdout/stderr goes to the file named
after '>' in its line. Finished job lines are recorded in LOG with exit codes.
"""
import argparse, subprocess, time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs"); ap.add_argument("log"); ap.add_argument("--slots", type=int, default=4)
    a = ap.parse_args()
    jobs = [l.strip() for l in open(a.jobs) if l.strip() and not l.startswith("#")]
    running = []
    log = open(a.log, "a")

    def note(msg):
        log.write(time.strftime("%H:%M:%S ") + msg + "\n"); log.flush()
    while jobs or running:
        for p, cmd in list(running):
            if p.poll() is not None:
                note("EXIT %d %s" % (p.returncode, cmd[:160])); running.remove((p, cmd))
        while jobs and len(running) < a.slots:
            cmd = jobs.pop(0)
            note("START " + cmd[:160])
            running.append((subprocess.Popen(cmd, shell=True, executable="/bin/bash"), cmd))
        time.sleep(10)
    note("ALL DONE")


if __name__ == "__main__":
    main()
