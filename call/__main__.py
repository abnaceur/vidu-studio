"""Start the call server without importing the web stack in spawned speech workers."""

if __name__ == "__main__":
    from .server import main

    main()
