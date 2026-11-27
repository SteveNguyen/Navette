from navette.runtime.cli import main

# guarded: a process started with multiprocessing "spawn" (runtime.reloc_worker) imports this module again under
# another name; unguarded, it would start a second Navette
if __name__ == "__main__":
    main()
