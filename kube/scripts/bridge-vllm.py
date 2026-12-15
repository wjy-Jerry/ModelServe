"""Forward the private kind bridge to the loopback WSL vLLM process."""
import argparse
import asyncio


async def copy(reader, writer, first_read_delay=0):
    while data := await reader.read(65536):
        if first_read_delay:
            await asyncio.sleep(first_read_delay)
            first_read_delay = 0
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()


async def handle(reader, writer, *, engine_port, response_delay):
    upstream_writer = None
    tasks = []
    try:
        upstream_reader, upstream_writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", engine_port), 3)
        tasks = [asyncio.create_task(copy(reader, upstream_writer)),
                 asyncio.create_task(copy(upstream_reader, writer, response_delay))]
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
        lambda reader, writer: handle(
            reader, writer, engine_port=args.engine_port, response_delay=args.delay_ms / 1000,
        ),
        args.bridge_ip, args.port,
    )
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bridge-ip", required=True)
    cli.add_argument("--port", type=int, default=18192)
    cli.add_argument("--engine-port", type=int, default=18092)
    cli.add_argument("--delay-ms", type=float, default=0, help="delay the first response bytes on each TCP connection")
    args = cli.parse_args()
    if not 0 <= args.delay_ms <= 5000:
        cli.error("--delay-ms must be between 0 and 5000")
    asyncio.run(main(args))
