// Ask -> intent, on the board, without the model.
//
// The story model continues prose; it cannot route. A table of phrases plus a
// couple of slot parsers answers the deterministic requests in microseconds
// and leaves everything else to generate_story(). Plain C++ with no Arduino
// headers, so the exact same code runs under g++ in a PC test.
//
// Ordering rule for ROUTE_TABLE: longer phrases first. A shorter phrase must
// never shadow a longer one ("讲一个故事" before "讲个"), and every entry is
// scored by its byte length, so a two-character match cannot beat a six.
//
// The router is deliberately allowed to say "I do not know". Guessing wrong
// (opening the lamp when the user asked for a story) is worse than asking.

#ifndef ROUTER_H
#define ROUTER_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum RouteIntent {
  ROUTE_NONE = 0,
  ROUTE_STORY,      // write a story, optionally about a topic
  ROUTE_TIME,       // how long has the board been up
  ROUTE_CALC,       // + - * / on two numbers
  ROUTE_LIGHT_ON,   // RGB LED on
  ROUTE_LIGHT_OFF,  // RGB LED off
  ROUTE_HELP,       // list what this thing can do
};

struct RouteHit {
  RouteIntent intent;
  int score;        // 0..100, higher is more certain
  RouteIntent alt;  // second-best different intent, for the clarify reply
  int alt_score;
  char topic[64];   // story subject, when one was found
  long a, b;        // ROUTE_CALC operands
  char op;          // '+', '-', '*', '/'
};

// Longest first. Byte length is the score, so "讲个故事" beats "讲个".
static const struct { const char *kw; RouteIntent intent; } ROUTE_TABLE[] = {
    // story: the phrases people actually type
    {"讲一个关于", ROUTE_STORY},
    {"讲个关于", ROUTE_STORY},
    {"讲一个故事", ROUTE_STORY},
    {"讲个故事", ROUTE_STORY},
    {"写一个故事", ROUTE_STORY},
    {"写个故事", ROUTE_STORY},
    {"写故事", ROUTE_STORY},
    {"说个故事", ROUTE_STORY},
    {"来一个故事", ROUTE_STORY},
    {"再来一篇", ROUTE_STORY},
    {"再来一个", ROUTE_STORY},
    {"我想听", ROUTE_STORY},
    {"我要听", ROUTE_STORY},
    {"讲一个", ROUTE_STORY},
    {"讲故事", ROUTE_STORY},
    {"讲个", ROUTE_STORY},
    // time: there is no RTC here, so the honest answer is uptime
    {"什么时间", ROUTE_TIME},
    {"多久了", ROUTE_TIME},
    {"几点", ROUTE_TIME},
    // light: the board's RGB LED stands in for a lamp
    {"打开灯", ROUTE_LIGHT_ON},
    {"灯打开", ROUTE_LIGHT_ON},
    {"开灯", ROUTE_LIGHT_ON},
    {"亮一点", ROUTE_LIGHT_ON},
    {"看不见", ROUTE_LIGHT_ON},
    {"太黑", ROUTE_LIGHT_ON},
    {"关掉灯", ROUTE_LIGHT_OFF},
    {"灯关掉", ROUTE_LIGHT_OFF},
    {"关灯", ROUTE_LIGHT_OFF},
    {"暗一点", ROUTE_LIGHT_OFF},
    {"太亮", ROUTE_LIGHT_OFF},
    // help
    {"你会什么", ROUTE_HELP},
    {"能做什么", ROUTE_HELP},
    {"帮助我", ROUTE_HELP},
    {"帮助", ROUTE_HELP},
};

static const int ROUTE_N = (int)(sizeof(ROUTE_TABLE) / sizeof(ROUTE_TABLE[0]));

// ---- small UTF-8 helpers ---------------------------------------------------
// Byte surgery is fine everywhere except the tail: cutting at cap-1 can land
// inside a three-byte hanzi, which then decodes as a replacement character.

static void route_trunc_utf8(char *s, int cap) {
  int n = (int)strlen(s);
  if (n < cap) return;
  n = cap - 1;
  while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) n--;
  s[n] = 0;
}

static void route_trim(char *s) {
  char *b = s;
  while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') b++;
  if (b != s) memmove(s, b, strlen(b) + 1);
  int n = (int)strlen(s);
  while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' ||
                   s[n - 1] == '\r' || s[n - 1] == '\n')) s[--n] = 0;
}

static void route_copy(char *dst, int cap, const char *src, int n) {
  if (n > cap - 1) n = cap - 1;
  memcpy(dst, src, n);
  dst[n] = 0;
  route_trunc_utf8(dst, cap);
}

// ---- slot parsers ----------------------------------------------------------
// Arabic digits and the ten single hanzi digits. "十五" is not handled: the
// arithmetic intent is for quick sums, not for reading numbers out loud.

static int route_read_num(const char **pp, long *out) {
  const char *p = *pp;
  while (*p == ' ') p++;
  if (*p >= '0' && *p <= '9') {
    long v = 0;
    while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; }
    *out = v;
    *pp = p;
    return 1;
  }
  static const char *D[] = {"零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"};
  for (int i = 0; i < 11; i++) {
    if (!strncmp(p, D[i], 3)) {
      *out = i;
      *pp = p + 3;
      return 1;
    }
  }
  return 0;
}

static int route_read_op(const char **pp, char *op) {
  const char *p = *pp;
  while (*p == ' ') p++;
  if (*p == '+' || *p == '-' || *p == '*' || *p == '/') {
    *op = *p;
    *pp = p + 1;
    return 1;
  }
  if (!strncmp(p, "加上", 6)) { *op = '+'; *pp = p + 6; return 1; }
  if (!strncmp(p, "加", 3))   { *op = '+'; *pp = p + 3; return 1; }
  if (!strncmp(p, "减去", 6)) { *op = '-'; *pp = p + 6; return 1; }
  if (!strncmp(p, "减", 3))   { *op = '-'; *pp = p + 3; return 1; }
  if (!strncmp(p, "乘以", 6)) { *op = '*'; *pp = p + 6; return 1; }
  if (!strncmp(p, "乘", 3))   { *op = '*'; *pp = p + 3; return 1; }
  if (!strncmp(p, "除以", 6)) { *op = '/'; *pp = p + 6; return 1; }
  if (!strncmp(p, "除", 3))   { *op = '/'; *pp = p + 3; return 1; }
  return 0;
}

static int route_parse_calc(const char *s, long *a, char *op, long *b) {
  for (const char *p = s; *p; p++) {
    const char *q = p;
    if (!route_read_num(&q, a)) continue;
    if (!route_read_op(&q, op)) continue;
    if (!route_read_num(&q, b)) continue;
    return 1;
  }
  return 0;
}

// "讲一个关于小猫找妈妈的故事" -> "小猫找妈妈"
static void route_topic(const char *text, char *out, int cap) {
  out[0] = 0;
  const char *p = strstr(text, "关于");
  if (p) {
    p += 6;
    const char *end = p + strlen(p);
    static const char *CUT[] = {"的故事", "故事", "吧", "。", "！", "？", "，", ","};
    for (int i = 0; i < 8; i++) {
      const char *c = strstr(p, CUT[i]);
      if (c && c < end) end = c;
    }
    route_copy(out, cap, p, (int)(end - p));
    route_trim(out);
    return;
  }
  // no "关于": strip the request shell instead
  p = text;  // strstr returned NULL: restart from the beginning
  static const char *PRE[] = {
      "请帮我", "帮我", "请给我", "给我", "我想听", "我要听",
      "再来一篇", "再来一个", "讲一个", "讲个", "讲故事", "讲",
      "写一个", "写个", "说一个", "说个", "来一个", "来个", "请",
  };
  // strip repeatedly: "给我讲个X的故事" needs 给我, then 讲个
  for (int guard = 0; guard < 6; guard++) {
    bool hit = false;
    for (int i = 0; i < (int)(sizeof(PRE) / sizeof(PRE[0])); i++) {
      size_t n = strlen(PRE[i]);
      if (!strncmp(p, PRE[i], n)) { p += n; hit = true; break; }
    }
    if (!hit) break;
  }
  const char *end = p + strlen(p);
  static const char *TAIL[] = {"的小故事", "的故事", "小故事", "故事", "吧", "。", "！", "？"};
  for (int guard = 0; guard < 6; guard++) {
    bool hit = false;
    for (int i = 0; i < 8; i++) {
      size_t n = strlen(TAIL[i]);
      if ((size_t)(end - p) >= n && !strncmp(end - n, TAIL[i], n)) {
        end -= n;
        hit = true;
        break;
      }
    }
    if (!hit) break;
  }
  route_copy(out, cap, p, (int)(end - p));
  route_trim(out);
}

// ---- the entry point -------------------------------------------------------

static RouteHit route_text(const char *text) {
  RouteHit h;
  memset(&h, 0, sizeof(h));
  h.intent = ROUTE_NONE;
  h.alt = ROUTE_NONE;

  if (!text || !*text) return h;

  // Arithmetic proves itself: two numbers and an operator. Check it first, so
  // "3 加 5" cannot be captured by the single-character "加" in the table.
  long a, b;
  char op;
  if (route_parse_calc(text, &a, &op, &b)) {
    h.intent = ROUTE_CALC;
    h.score = 90;
    h.a = a;
    h.b = b;
    h.op = op;
    return h;
  }

  int best = 0, second = 0;
  RouteIntent best_i = ROUTE_NONE, second_i = ROUTE_NONE;
  for (int i = 0; i < ROUTE_N; i++) {
    if (!strstr(text, ROUTE_TABLE[i].kw)) continue;
    int s = 40 + 2 * (int)strlen(ROUTE_TABLE[i].kw);
    if (s > 90) s = 90;
    RouteIntent it = ROUTE_TABLE[i].intent;
    if (it == best_i) {
      if (s > best) best = s;
    } else if (s > best) {
      second = best;
      second_i = best_i;
      best = s;
      best_i = it;
    } else if (s > second) {
      second = s;
      second_i = it;
    }
  }
  h.intent = best_i;
  h.score = best;
  h.alt = second_i;
  h.alt_score = second;

  if (best_i == ROUTE_STORY) route_topic(text, h.topic, sizeof(h.topic));
  return h;
}

// True when the text reads like a question rather than a story opening. Used
// only for the fallback: an unknown question gets a clarify reply, an unknown
// opening still goes to the model (continuation must keep working).
static bool route_is_question(const char *text) {
  if (!text) return false;
  if (strstr(text, "？") || strstr(text, "?")) return true;
  size_t n = strlen(text);
  if (n >= 3 && (!strncmp(text + n - 3, "吗", 3) || !strncmp(text + n - 3, "呢", 3)))
    return true;
  // Request-shaped words, not just question marks: "帮我写代码" is not a story
  // opening, and pretending it is would make the board start narrating.
  static const char *Q[] = {"怎么", "为什么", "是不是", "能不能", "可以吗", "什么", "哪",
                            "帮我", "请帮", "写代码", "翻译", "解释", "介绍", "查一下"};
  for (int i = 0; i < (int)(sizeof(Q) / sizeof(Q[0])); i++)
    if (strstr(text, Q[i])) return true;
  return false;
}

#endif
