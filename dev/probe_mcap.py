# -*- coding: utf-8 -*-
"""探测 TUM MCAP 文件的通道与 schema 结构（流式读取，不要求文件完整）。"""
import sys
from pathlib import Path

from mcap.reader import make_reader
from mcap.exceptions import McapError

path = Path(sys.argv[1])
print('文件:', path.name, f'{path.stat().st_size / 1e6:.1f} MB')
with path.open('rb') as stream:
    reader = make_reader(stream)
    seen = 0
    schemas = {}
    channels = {}
    try:
        for schema, channel, message in reader.iter_messages(start_time=0, log_time_order=True):
            schemas[schema.id] = (schema.name, schema.encoding)
            channels[channel.id] = (channel.topic, channel.schema_id)
            if channel.id not in channels:
                continue
            seen += 1
            if seen <= 3:
                print(f'  schema={schema.name} encoding={schema.encoding} topic={channel.topic} '
                      f'len={len(message.data)}')
            if seen >= 50:
                break
    except McapError as error:
        print('  McapError:', error)
    except Exception as error:
        print('  读取中断:', type(error).__name__, error)
print('通道数:', len(channels))
for cid, (topic, sid) in list(channels.items())[:12]:
    print('  channel:', cid, topic, 'schema:', schemas.get(sid))
for sid, info in list(schemas.items())[:8]:
    print('  schema', sid, info)
