from adm_webshop.training.common import *
def main():
    launcher=actor.load_module('gigpo_training_launcher',ACTOR_DIR/'launcher.py')
    launcher.RUN=RUN; launcher.HERE=HERE; launcher.verify=verify
    return launcher.main()
if __name__=='__main__': sys.exit(main())
