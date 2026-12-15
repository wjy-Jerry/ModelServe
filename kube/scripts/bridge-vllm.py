"""Forward the private kind bridge to the loopback WSL vLLM process."""
import argparse
import asyncio


async def copy(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()


async def handle(reader, writer, *, engine_port):
    upstream_writer = None
    tasks = []
    try:
        upstream_reader, upstream_writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", engine_port), 3)
        tasks = [asyncio.create_task(copy(reader, upstream_writer)),
                 asyncio.create_task(copy(upstream_reader, writer))]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except (OSError, TimeoutError):
        pass
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        if upstream_writer is not None:
            upstream_writer.close()


async def main(args):
    server = await asyncio.start_server(
        lambda reader, writer: handle(reader, writer, engine_port=args.engine_port),
        args.bridge_ip, args.port,
    )
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bridge-ip", required=True)
    cli.add_argument("--port", type=int, default=18192)
    cli.add_argument("--engine-port", type=int, default=18092)
    asyncio.run(main(cli.parse_args()))
