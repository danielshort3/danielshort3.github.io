// Stored ZIP archives for local media. Keep the payload as blobs to avoid copying the batch.
(() => {
  'use strict';

  const maxBytes = 64 * 1024 * 1024;

  const uniqueName = (value, names) => {
    const name = String(value || 'file').replace(/[\\/:*?"<>|\x00-\x1f]/g, '_').replace(/^\.+$/, '_');
    const dot = name.lastIndexOf('.');
    const base = dot > 0 ? name.slice(0, dot) : name;
    const ext = dot > 0 ? name.slice(dot) : '';
    let candidate = name;
    let index = 2;
    while (names.has(candidate.toLowerCase())) {
      candidate = base + '-' + index++ + ext;
    }
    names.add(candidate.toLowerCase());
    return candidate;
  };

  const CRC_TABLE = (() => {
    const table = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let j = 0; j < 8; j++) {
        c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1;
      }
      table[i] = c;
    }
    return table;
  })();

  const crc32 = (data) => {
    let crc = 0xFFFFFFFF;
    for (let i = 0; i < data.length; i++) {
      crc = CRC_TABLE[(crc ^ data[i]) & 0xFF] ^ (crc >>> 8);
    }
    return (crc ^ 0xFFFFFFFF) >>> 0;
  };

  const getDosTimestamp = () => {
    const now = new Date();
    const year = Math.max(1980, now.getFullYear());
    const month = now.getMonth() + 1;
    const day = now.getDate();
    const hours = now.getHours();
    const minutes = now.getMinutes();
    const seconds = Math.floor(now.getSeconds() / 2);
    return {
      dosDate: ((year - 1980) << 9) | (month << 5) | day,
      dosTime: (hours << 11) | (minutes << 5) | seconds
    };
  };

  const buildZipBlob = async (files) => {
    const parts = [];
    const centralParts = [];
    const encoder = new TextEncoder();
    const { dosDate, dosTime } = getDosTimestamp();
    const fileCount = files.length;
    if (!fileCount || fileCount > 65535 || files.reduce((sum, file) => sum + file.blob.size, 0) > maxBytes) {
      throw new Error('Select a smaller batch or download files individually.');
    }
    const names = new Set();
    let offset = 0;
    let centralSize = 0;
    const zipFlags = 0x0800;
    const zipVersion = 20;

    for (let i = 0; i < fileCount; i++) {
      const file = files[i];
      const nameBytes = encoder.encode(uniqueName(file.name, names));
      if (nameBytes.length > 65535) throw new Error('A file name is too long.');
      const data = new Uint8Array(await file.blob.arrayBuffer());
      const crc = crc32(data);
      const localHeader = new Uint8Array(30 + nameBytes.length);
      const view = new DataView(localHeader.buffer);
      view.setUint32(0, 0x04034b50, true);
      view.setUint16(4, zipVersion, true);
      view.setUint16(6, zipFlags, true);
      view.setUint16(8, 0, true);
      view.setUint16(10, dosTime, true);
      view.setUint16(12, dosDate, true);
      view.setUint32(14, crc, true);
      view.setUint32(18, data.length, true);
      view.setUint32(22, data.length, true);
      view.setUint16(26, nameBytes.length, true);
      view.setUint16(28, 0, true);
      localHeader.set(nameBytes, 30);
      const localOffset = offset;
      parts.push(localHeader, file.blob);
      offset += localHeader.length + data.length;

      const centralHeader = new Uint8Array(46 + nameBytes.length);
      const cview = new DataView(centralHeader.buffer);
      cview.setUint32(0, 0x02014b50, true);
      cview.setUint16(4, zipVersion, true);
      cview.setUint16(6, zipVersion, true);
      cview.setUint16(8, zipFlags, true);
      cview.setUint16(10, 0, true);
      cview.setUint16(12, dosTime, true);
      cview.setUint16(14, dosDate, true);
      cview.setUint32(16, crc, true);
      cview.setUint32(20, data.length, true);
      cview.setUint32(24, data.length, true);
      cview.setUint16(28, nameBytes.length, true);
      cview.setUint16(30, 0, true);
      cview.setUint16(32, 0, true);
      cview.setUint16(34, 0, true);
      cview.setUint16(36, 0, true);
      cview.setUint32(38, 0, true);
      cview.setUint32(42, localOffset, true);
      centralHeader.set(nameBytes, 46);
      centralParts.push(centralHeader);
      centralSize += centralHeader.length;
    }

    const centralOffset = offset;
    parts.push(...centralParts);

    const endRecord = new Uint8Array(22);
    const endView = new DataView(endRecord.buffer);
    endView.setUint32(0, 0x06054b50, true);
    endView.setUint16(4, 0, true);
    endView.setUint16(6, 0, true);
    endView.setUint16(8, fileCount, true);
    endView.setUint16(10, fileCount, true);
    endView.setUint32(12, centralSize, true);
    endView.setUint32(16, centralOffset, true);
    endView.setUint16(20, 0, true);
    parts.push(endRecord);

    return new Blob(parts, { type: 'application/zip' });
  };

  window.MediaZip = { buildZipBlob, maxBytes };
})();
