"""Run gigpo_actor's bounded one-GPU launcher with this directory's worker, report and study."""
from paired import *


def main():
    # The launcher starts this directory's worker and tears down every child.
    launcher = actor.load_module('gigpo_pair_bounded_launcher', ACTOR_DIR/'launcher.py')
    launcher.RUN = RUN
    launcher.HERE = HERE
    launcher.verify = verify
    return launcher.main()

if __name__=='__main__':
    sys.exit(main())
