import argparse
from .app import Simulator


def main():
    parser=argparse.ArgumentParser(description="Skin machining / active target kinematic viewer")
    parser.add_argument("--config",default=None,help="Scene JSON; defaults to the last saved/loaded scene")
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8080)
    args=parser.parse_args()
    Simulator(args.config,args.host,args.port).run()


if __name__=="__main__":
    main()
