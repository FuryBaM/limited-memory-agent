#include "layout.hpp"
#include <array>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace std;
constexpr uint64_t max_header = 100000000;
void check(bool ok) {
  if (!ok)
    throw int(MARA_FORMAT);
}
void io(bool ok) {
  if (!ok)
    throw int(MARA_FILE);
}
bool little() {
  uint16_t a = 1;
  return *reinterpret_cast<unsigned char *>(&a) == 1;
}
void swap32(char *p, int64_t bytes) {
  for (int64_t i = 0; i < bytes; i += 4)
    reverse(p + i, p + i + 4);
}
void utf8(const string &s) {
  for (size_t i = 0; i < s.size();) {
    unsigned a = (unsigned char)s[i++];
    check(a != 0);
    if (a < 128)
      continue;
    check(a >= 194 && a <= 244);
    unsigned n = a < 224 ? 1 : a < 240 ? 2 : 3;
    unsigned cp = a & (63u >> n);
    for (unsigned j = 0; j < n; ++j) {
      check(i < s.size());
      unsigned b = (unsigned char)s[i++];
      check((b & 192) == 128);
      cp = cp * 64 + (b & 63);
    }
    check((n != 2 || cp >= 2048) && (n != 3 || cp >= 65536) && cp <= 0x10ffff &&
          (cp < 0xd800 || cp > 0xdfff));
  }
}
string quote(const string &s) {
  utf8(s);
  const char hex[] = "0123456789abcdef";
  string r = "\"";
  for (unsigned char c : s) {
    if (c < 32) {
      r += "\\u00";
      r += hex[c >> 4];
      r += hex[c & 15];
    } else {
      if (c == '"' || c == '\\')
        r += '\\';
      r += char(c);
    }
  }
  return r + '"';
}
struct Spec {
  string name;
  int dtype = 0, rank = 0;
  array<int64_t, 4> shape{};
  int64_t begin = 0, end = 0;
};
// Parse only the fixed safetensors grammar. No recursive generic JSON tree.
struct Parser {
  const string &s;
  size_t i = 0;
  char next() {
    check(i < s.size());
    return s[i++];
  }
  void ws() {
    while (i < s.size() && strchr(" \r\n\t", s[i]))
      ++i;
  }
  bool take(char c) {
    ws();
    if (i == s.size() || s[i] != c)
      return false;
    ++i;
    return true;
  }
  void expect(char c) { check(take(c)); }
  unsigned hex4() {
    unsigned cp = 0;
    for (int j = 0; j < 4; ++j) {
      char c = next();
      if (c >= 'A' && c <= 'F')
        c += 32;
      check((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
      cp = 16 * cp + (c <= '9' ? c - '0' : c - 'a' + 10);
    }
    return cp;
  }
  string str() {
    expect('"');
    string r;
    while (true) {
      unsigned char c = next();
      if (c == '"')
        break;
      check(c >= 32);
      if (c != '\\') {
        r += char(c);
        continue;
      }
      c = next();
      if (c != 'u') {
        const string allowed = "\"\\/bfnrt";
        auto pos = allowed.find(c);
        check(pos != string::npos);
        r += "\"\\/\b\f\n\r\t"[pos];
        continue;
      }
      unsigned cp = hex4();
      if (cp >= 0xd800 && cp <= 0xdbff) {
        check(next() == '\\' && next() == 'u');
        unsigned lo = hex4();
        check(lo >= 0xdc00 && lo <= 0xdfff);
        cp = 65536 + (cp - 0xd800) * 1024 + lo - 0xdc00;
      }
      if (cp < 128)
        r += char(cp);
      else {
        if (cp >= 65536)
          r += char(240 | (cp >> 18));
        if (cp >= 2048)
          r += char((cp >= 65536 ? 128 : 224) | ((cp >> 12) & 63));
        r += char((cp >= 2048 ? 128 : 192) | ((cp >> 6) & 63));
        r += char(128 | (cp & 63));
      }
    }
    utf8(r);
    return r;
  }
  int64_t number() {
    ws();
    check(i < s.size() && s[i] >= '0' && s[i] <= '9');
    int64_t v;
    auto p = s.data() + i;
    auto result = from_chars(p, s.data() + s.size(), v);
    check(result.ec == errc() && (*p != '0' || result.ptr == p + 1));
    i = result.ptr - s.data();
    return v;
  }
  template <class F> void object(F read) {
    set<string> keys;
    expect('{');
    if (take('}'))
      return;
    do {
      auto key = str();
      check(keys.size() < 100000 && keys.insert(key).second);
      expect(':');
      read(key);
    } while (take(','));
    expect('}');
  }
  Spec spec(const string &name) {
    Spec v;
    v.name = name;
    int mask = 0;
    object([&](const string &k) {
      if (k == "dtype") {
        auto d = str();
        check(d == "F32" || d == "I32");
        v.dtype = d == "F32" ? MARA_F32 : MARA_I32;
        mask |= 1;
      } else if (k == "shape") {
        expect('[');
        if (!take(']')) {
          do {
            check(v.rank < 4);
            v.shape[v.rank++] = number();
          } while (take(','));
          expect(']');
        }
        mask |= 2;
      } else if (k == "data_offsets") {
        expect('[');
        v.begin = number();
        expect(',');
        v.end = number();
        expect(']');
        mask |= 4;
      } else
        check(false);
    });
    int64_t bytes = 4;
    for (int j = v.rank - 1; j >= 0; --j) {
      auto d = v.shape[j];
      check(d <= max_bytes / 4 && (!d || bytes <= max_bytes / d));
      bytes *= d;
    }
    check(mask == 7 && v.begin % 4 == 0 && v.end >= v.begin &&
          v.end - v.begin == bytes);
    return v;
  }
};
char *copy_string(const string &s) {
  char *p = new char[s.size() + 1];
  memcpy(p, s.c_str(), s.size() + 1);
  return p;
}
void load(const char *path, MaraFile &out) {
  ifstream f(filesystem::u8path(path), ios::binary | ios::ate);
  io(bool(f));
  int64_t len = f.tellg();
  check(len >= 10);
  f.seekg(0);
  unsigned char b[8];
  io(bool(f.read(reinterpret_cast<char *>(b), 8)));
  uint64_t h = 0;
  for (int j = 7; j >= 0; --j)
    h = (h << 8) | b[j];
  check(h >= 2 && h <= max_header && h <= uint64_t(len - 8));
  int64_t body = len - 8 - int64_t(h);
  check(body <= max_bytes);
  string header(h, ' ');
  io(bool(f.read(header.data(), h)));
  check(header[0] == '{' && header.find('\0') == string::npos);
  Parser p{header};
  vector<Spec> specs;
  vector<pair<string, string>> meta;
  p.object([&](const string &name) {
    if (name == "__metadata__")
      p.object([&](const string &k) { meta.emplace_back(k, p.str()); });
    else
      specs.push_back(p.spec(name));
  });
  p.ws();
  check(p.i == header.size());
  sort(specs.begin(), specs.end(), [](const Spec &a, const Spec &b) {
    return a.begin == b.begin ? a.end < b.end : a.begin < b.begin;
  });
  int64_t pos = 0;
  for (auto &v : specs) {
    check(pos == v.begin && v.end <= body);
    pos = v.end;
  }
  check(pos == body);
  out.metadata = new MaraMetadata[meta.size()]{};
  out.metadata_count = meta.size();
  for (size_t j = 0; j < meta.size(); ++j) {
    out.metadata[j].key = copy_string(meta[j].first);
    out.metadata[j].value = copy_string(meta[j].second);
  }
  out.entries = new MaraEntry[specs.size()]{};
  out.count = specs.size();
  for (size_t j = 0; j < specs.size(); ++j) {
    auto &v = specs[j];
    auto &e = out.entries[j];
    e.name = copy_string(v.name);
    int rc = mara_tensor_create(&e.tensor, v.dtype, v.rank, v.shape.data());
    if (rc)
      throw rc;
    char *data = static_cast<char *>(e.tensor.data);
    io(bool(f.read(data, v.end - v.begin)));
    if (!little())
      swap32(data, v.end - v.begin);
  }
}
void save(const char *path, const MaraFile &src) {
  check(src.count >= 0 && src.metadata_count >= 0 && src.count < 100000 &&
        src.metadata_count <= 100000);
  check((!src.count || src.entries) && (!src.metadata_count || src.metadata));
  string h = "{";
  set<string> names;
  if (src.metadata_count) {
    h += "\"__metadata__\":{";
    for (int64_t i = 0; i < src.metadata_count; ++i) {
      auto &m = src.metadata[i];
      check(m.key && m.value && names.insert(m.key).second);
      if (i)
        h += ',';
      h += quote(m.key) + ":" + quote(m.value);
    }
    h += '}';
  }
  names.clear();
  int64_t offset = 0;
  for (int64_t i = 0; i < src.count; ++i) {
    auto &e = src.entries[i];
    auto &t = e.tensor;
    auto bytes = size_of(&t) * 4;
    check(e.name && strcmp(e.name, "__metadata__") &&
          names.insert(e.name).second);
    check(bytes >= 0 && offset <= max_bytes - bytes);
    if (i || src.metadata_count)
      h += ',';
    h += quote(e.name) + ":{\"dtype\":\"" +
         (t.dtype == MARA_F32 ? "F32" : "I32") + "\",\"shape\":[";
    for (int j = 0; j < t.ndim; ++j) {
      if (j)
        h += ',';
      h += to_string(t.shape[j]);
    }
    h += "],\"data_offsets\":[" + to_string(offset) + "," +
         to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  h += '}';
  while (h.size() % 8)
    h += ' ';
  check(h.size() <= max_header);
  ofstream f(filesystem::u8path(path), ios::binary | ios::trunc);
  io(bool(f));
  for (int i = 0; i < 8; ++i)
    f.put(char(uint64_t(h.size()) >> (8 * i)));
  f.write(h.data(), h.size());
  for (int64_t i = 0; i < src.count; ++i) {
    auto &t = src.entries[i].tensor;
    int64_t bytes = 4 * size_of(&t);
    auto p = static_cast<char *>(t.data);
    if (little())
      f.write(p, bytes);
    else {
      string tmp(p, bytes);
      swap32(tmp.data(), bytes);
      f.write(tmp.data(), bytes);
    }
  }
  f.close();
  io(bool(f));
}
} // namespace
int mara_file_free(MaraFile *f) {
  if (!f)
    return MARA_INVALID;
  for (int64_t i = 0; i < f->count; ++i) {
    delete[] f->entries[i].name;
    mara_tensor_free(&f->entries[i].tensor);
  }
  for (int64_t i = 0; i < f->metadata_count; ++i) {
    delete[] f->metadata[i].key;
    delete[] f->metadata[i].value;
  }
  delete[] f->metadata;
  delete[] f->entries;
  *f = {};
  return 0;
}
int mara_safetensors_load(const char *path, MaraFile *out) {
  if (!path || !out || out->entries || out->metadata)
    return MARA_INVALID;
  try {
    load(path, *out);
    return 0;
  } catch (int code) {
    mara_file_free(out);
    return code;
  } catch (const std::bad_alloc &) {
    mara_file_free(out);
    return MARA_MEMORY;
  } catch (...) {
    mara_file_free(out);
    return MARA_FORMAT;
  }
}
int mara_safetensors_save(const char *path, const MaraFile *src) {
  if (!path || !src)
    return MARA_INVALID;
  try {
    save(path, *src);
    return 0;
  } catch (int code) {
    return code;
  } catch (const std::bad_alloc &) {
    return MARA_MEMORY;
  } catch (...) {
    return MARA_FORMAT;
  }
}
