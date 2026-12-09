from adm_webshop.training.common import *
if __name__=='__main__':
    p=RUN/'collection.json'
    if p.exists(): print(__import__('json').dumps(read(p)))
