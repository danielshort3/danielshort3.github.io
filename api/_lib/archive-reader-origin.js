'use strict';

function getArchiveFunctionOrigin(env = process.env) {
  const value = String(env.ARCHIVE_READER_FUNCTION_URL || '').trim();
  if (!/^https:\/\/[a-z0-9]{1,63}\.lambda-url\.us-east-2\.on\.aws\/?$/.test(value)) return '';
  return value.replace(/\/$/, '');
}

module.exports = { getArchiveFunctionOrigin };
