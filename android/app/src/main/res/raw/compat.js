/*
 * StatsPro for Android: small additions for phones whose built-in browser engine (Android System
 * WebView) is older than Chrome 122. Streamlit's page uses a few newer JavaScript functions; on an
 * older engine it stops with an error and stays blank. Each function is added only if it is missing,
 * so up-to-date phones are not affected.
 */
(function () {
  'use strict';
  function def(target, name, value) {
    if (target && !(name in target)) {
      Object.defineProperty(target, name, { value: value, writable: true, configurable: true });
    }
  }

  // ---- Iterator helpers (Chrome 122): map.keys().toArray() and friends.
  var IteratorProto = Object.getPrototypeOf(Object.getPrototypeOf([][Symbol.iterator]()));
  function steps(it) {
    var out = {};
    out[Symbol.iterator] = function () { return { next: function () { return it.next(); } }; };
    return out;
  }
  def(IteratorProto, 'toArray', function () { var r = []; for (var x of steps(this)) r.push(x); return r; });
  def(IteratorProto, 'forEach', function (f) { var i = 0; for (var x of steps(this)) f(x, i++); });
  def(IteratorProto, 'reduce', function (f, init) {
    var i = 0, acc = init, first = arguments.length < 2;
    for (var x of steps(this)) {
      if (first) { acc = x; first = false; i++; continue; }
      acc = f(acc, x, i++);
    }
    if (first) throw new TypeError('Reduce of empty iterator with no initial value');
    return acc;
  });
  def(IteratorProto, 'some', function (f) { var i = 0; for (var x of steps(this)) if (f(x, i++)) return true; return false; });
  def(IteratorProto, 'every', function (f) { var i = 0; for (var x of steps(this)) if (!f(x, i++)) return false; return true; });
  def(IteratorProto, 'find', function (f) { var i = 0; for (var x of steps(this)) if (f(x, i++)) return x; return undefined; });
  def(IteratorProto, 'map', function* (f) { var i = 0; for (var x of steps(this)) yield f(x, i++); });
  def(IteratorProto, 'filter', function* (f) { var i = 0; for (var x of steps(this)) if (f(x, i++)) yield x; });
  def(IteratorProto, 'take', function* (n) { if (n <= 0) return; var i = 0; for (var x of steps(this)) { yield x; if (++i >= n) return; } });
  def(IteratorProto, 'drop', function* (n) { var i = 0; for (var x of steps(this)) { if (i++ >= n) yield x; } });
  def(IteratorProto, 'flatMap', function* (f) { var i = 0; for (var x of steps(this)) yield* f(x, i++); });
  if (typeof globalThis.Iterator === 'undefined') {
    var Iter = function Iterator() {};
    Iter.prototype = IteratorProto;
    Iter.from = function (o) {
      var it = typeof o[Symbol.iterator] === 'function' ? o[Symbol.iterator]() : o;
      if (it instanceof Iter) return it;
      var wrapped = Object.create(IteratorProto);
      wrapped.next = function () { return it.next(); };
      return wrapped;
    };
    def(globalThis, 'Iterator', Iter);
  }

  // ---- Set methods (Chrome 122).
  var SP = Set.prototype;
  function keysOf(o) { return o instanceof Set || o instanceof Map ? o.keys() : o.keys(); }
  def(SP, 'union', function (o) { var r = new Set(this); for (var x of keysOf(o)) r.add(x); return r; });
  def(SP, 'intersection', function (o) { var r = new Set(); for (var x of this) if (o.has(x)) r.add(x); return r; });
  def(SP, 'difference', function (o) { var r = new Set(); for (var x of this) if (!o.has(x)) r.add(x); return r; });
  def(SP, 'symmetricDifference', function (o) {
    var r = new Set(this);
    for (var x of keysOf(o)) { if (this.has(x)) r.delete(x); else r.add(x); }
    return r;
  });
  def(SP, 'isSubsetOf', function (o) { for (var x of this) if (!o.has(x)) return false; return true; });
  def(SP, 'isSupersetOf', function (o) { for (var x of keysOf(o)) if (!this.has(x)) return false; return true; });
  def(SP, 'isDisjointFrom', function (o) { for (var x of this) if (o.has(x)) return false; return true; });

  // ---- Grouping (Chrome 117), Promise.withResolvers (119), Array.fromAsync (121).
  def(Object, 'groupBy', function (items, f) {
    var r = Object.create(null), i = 0;
    for (var x of items) { var k = f(x, i++); (r[k] || (r[k] = [])).push(x); }
    return r;
  });
  def(Map, 'groupBy', function (items, f) {
    var r = new Map(), i = 0;
    for (var x of items) { var k = f(x, i++); if (!r.has(k)) r.set(k, []); r.get(k).push(x); }
    return r;
  });
  def(Promise, 'withResolvers', function () {
    var resolve, reject;
    var promise = new this(function (a, b) { resolve = a; reject = b; });
    return { promise: promise, resolve: resolve, reject: reject };
  });
  def(Array, 'fromAsync', async function (items, f) {
    var r = [], i = 0;
    if (items[Symbol.asyncIterator]) { for await (var x of items) r.push(f ? await f(x, i++) : x); }
    else { for (var y of items) { var v = await y; r.push(f ? await f(v, i++) : v); } }
    return r;
  });

  // ---- Copying array methods (Chrome 110) and findLast (Chrome 97).
  var AP = Array.prototype;
  def(AP, 'toSorted', function (f) { return this.slice().sort(f); });
  def(AP, 'toReversed', function () { return this.slice().reverse(); });
  def(AP, 'toSpliced', function () { var c = this.slice(); c.splice.apply(c, arguments); return c; });
  def(AP, 'with', function (i, v) { var c = this.slice(); c[i < 0 ? c.length + i : i] = v; return c; });
  def(AP, 'findLast', function (f) { for (var i = this.length - 1; i >= 0; i--) if (f(this[i], i, this)) return this[i]; return undefined; });
  def(AP, 'findLastIndex', function (f) { for (var i = this.length - 1; i >= 0; i--) if (f(this[i], i, this)) return i; return -1; });
  def(AP, 'at', function (i) { i = Math.trunc(i) || 0; if (i < 0) i += this.length; return this[i]; });
  def(String.prototype, 'at', function (i) { i = Math.trunc(i) || 0; if (i < 0) i += this.length; return this.charAt(i) || undefined; });
  def(Object, 'hasOwn', function (o, k) { return Object.prototype.hasOwnProperty.call(o, k); });
})();
