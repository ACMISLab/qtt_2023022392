/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3644
 * Dataset record id: teacher::codenet_8ba417d6b2354a69_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ba417d6b2354a69_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int decode(char *str) {
  int num = 0;
  int prev = 1;
  for (int i = 0; str[i] != '\0'; ++i) {
    char ch = str[i];
    if (ch >= '0' && ch <= '9') {
      prev = ch - '0';
    } else {
      int value = 0;
      switch (ch) {
        case 'm': value = 1000; break;
        case 'c': value = 100; break;
        case 'x': value = 10; break;
        case 'i': value = 1; break;
        default: value = 0; break;
      }
      num += prev * value;
      prev = 1;
    }
  }
  return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode(char *str)
{
  int num = 0;
  int prev = 1;

  int32_t buf_m[256];
  int32_t buf_c[256];
  int32_t buf_x[256];
  int32_t buf_i[256];
  int cm = 0, cc = 0, cx = 0, ci = 0;

  int32_t red_out[1];

  for (int pos = 0; str[pos] != '\0'; ++pos) {
    char ch = str[pos];
    if (ch >= '0' && ch <= '9') {
      prev = (int)(ch - '0');
      continue;
    }

    switch (ch) {
      case 'm':
        buf_m[cm++] = (int32_t)prev;
        if (cm == 256) {
          int idx = 0;
          size_t vlmax = __riscv_vsetvl_e32m1((size_t)cm);
          vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
          while (idx < cm) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cm - idx));
            vint32m1_t vprev = __riscv_vle32_v_i32m1(buf_m + idx, vl);
            vint32m1_t vprod = __riscv_vmul_vx_i32m1(vprev, 1000, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
            idx += (int)vl;
          }
          vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
          vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
          size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
          __riscv_vse32_v_i32m1(red_out, vrs, vl1);
          num += (int)red_out[0];
          cm = 0;
        }
        break;
      case 'c':
        buf_c[cc++] = (int32_t)prev;
        if (cc == 256) {
          int idx = 0;
          size_t vlmax = __riscv_vsetvl_e32m1((size_t)cc);
          vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
          while (idx < cc) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cc - idx));
            vint32m1_t vprev = __riscv_vle32_v_i32m1(buf_c + idx, vl);
            vint32m1_t vprod = __riscv_vmul_vx_i32m1(vprev, 100, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
            idx += (int)vl;
          }
          vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
          vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
          size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
          __riscv_vse32_v_i32m1(red_out, vrs, vl1);
          num += (int)red_out[0];
          cc = 0;
        }
        break;
      case 'x':
        buf_x[cx++] = (int32_t)prev;
        if (cx == 256) {
          int idx = 0;
          size_t vlmax = __riscv_vsetvl_e32m1((size_t)cx);
          vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
          while (idx < cx) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cx - idx));
            vint32m1_t vprev = __riscv_vle32_v_i32m1(buf_x + idx, vl);
            vint32m1_t vprod = __riscv_vmul_vx_i32m1(vprev, 10, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
            idx += (int)vl;
          }
          vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
          vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
          size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
          __riscv_vse32_v_i32m1(red_out, vrs, vl1);
          num += (int)red_out[0];
          cx = 0;
        }
        break;
      case 'i':
        buf_i[ci++] = (int32_t)prev;
        if (ci == 256) {
          int idx = 0;
          size_t vlmax = __riscv_vsetvl_e32m1((size_t)ci);
          vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
          while (idx < ci) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(ci - idx));
            vint32m1_t vprev = __riscv_vle32_v_i32m1(buf_i + idx, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vprev, vl);
            idx += (int)vl;
          }
          vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
          vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
          size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
          __riscv_vse32_v_i32m1(red_out, vrs, vl1);
          num += (int)red_out[0];
          ci = 0;
        }
        break;
      default:
        break;
    }

    prev = 1;
  }

  if (cm) {
    int idx = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cm);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    while (idx < cm) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(cm - idx));
      vint32m1_t vprev = __riscv_vle32_v_i32m1(buf_m + idx, vl);
      vint32m1_t vprod = __riscv_vmul_vx_i32m1(vprev, 1000, vl);
      vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
      idx += (int)vl;
    }
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(red_out, vrs, vl1);
    num += (int)red_out[0];
  }
  if (cc) {
    int idx = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cc);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    while (idx < cc) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(cc - idx));
      vint32m1_t vprev = __riscv_vle32_v_i32m1(buf_c + idx, vl);
      vint32m1_t vprod = __riscv_vmul_vx_i32m1(vprev, 100, vl);
      vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
      idx += (int)vl;
    }
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(red_out, vrs, vl1);
    num += (int)red_out[0];
  }
  if (cx) {
    int idx = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cx);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    while (idx < cx) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(cx - idx));
      vint32m1_t vprev = __riscv_vle32_v_i32m1(buf_x + idx, vl);
      vint32m1_t vprod = __riscv_vmul_vx_i32m1(vprev, 10, vl);
      vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
      idx += (int)vl;
    }
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(red_out, vrs, vl1);
    num += (int)red_out[0];
  }
  if (ci) {
    int idx = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)ci);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    while (idx < ci) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(ci - idx));
      vint32m1_t vprev = __riscv_vle32_v_i32m1(buf_i + idx, vl);
      vacc = __riscv_vadd_vv_i32m1(vacc, vprev, vl);
      idx += (int)vl;
    }
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(red_out, vrs, vl1);
    num += (int)red_out[0];
  }

  return num;
}
