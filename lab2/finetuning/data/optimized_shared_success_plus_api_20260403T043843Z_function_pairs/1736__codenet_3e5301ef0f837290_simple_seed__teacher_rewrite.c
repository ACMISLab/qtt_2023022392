/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1736
 * Dataset record id: teacher::codenet_3e5301ef0f837290_simple_seed::grounded_direct_v1
 * sample_id: codenet_3e5301ef0f837290_simple_seed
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
int cnt(int y, int m, int d, const int *month_days){
  int res = 0;
  while (y < 1000) {
    int limit = month_days[m & 1];
    if ((!(m & 1)) && (!(y % 3))) {
      limit += 1;
    }
    d += 1;
    res += 1;
    if (d > limit) {
      d = 1;
      m += 1;
    }
    if (m > 10) {
      m = 1;
      y += 1;
    }
  }
  return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cnt(int y, int m, int d, const int *month_days)
{
  if (y >= 1000) return 0;

  if (m < 1 || m > 10) {
    int res = 0;
    while (y < 1000) {
      int limit = month_days[m & 1];
      if ((!(m & 1)) && (!(y % 3))) limit += 1;
      d += 1;
      res += 1;
      if (d > limit) {
        d = 1;
        m += 1;
      }
      if (m > 10) {
        m = 1;
        y += 1;
      }
    }
    return res;
  }

  {
    int limit0 = month_days[m & 1];
    if ((!(m & 1)) && (!(y % 3))) limit0 += 1;
    if (d < 1 || d > limit0) {
      int res = 0;
      while (y < 1000) {
        int limit = month_days[m & 1];
        if ((!(m & 1)) && (!(y % 3))) limit += 1;
        d += 1;
        res += 1;
        if (d > limit) {
          d = 1;
          m += 1;
        }
        if (m > 10) {
          m = 1;
          y += 1;
        }
      }
      return res;
    }
  }

  const int even_base = month_days[0];
  const int odd_base = month_days[1];
  const int year_base = 5 * even_base + 5 * odd_base;

  int doy = 0;
  for (int mm = 1; mm < m; ++mm) {
    int l = month_days[mm & 1];
    if ((!(mm & 1)) && (!(y % 3))) l += 1;
    doy += l;
  }
  doy += d;

  const int year_total = year_base + ((y % 3) ? 0 : 5);
  int64_t res64 = (int64_t)year_total - (int64_t)doy + 1;

  if (y < 999) {
    int yr = y + 1;
    int remaining = 999 - y;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
    int32_t buf[vlmax];
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (remaining > 0) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
      for (size_t i = 0; i < vl; ++i) {
        int cur = yr + (int)i;
        buf[i] = (int32_t)(year_base + ((cur % 3) ? 0 : 5));
      }

      vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)buf, vl);
      vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

      yr += (int)vl;
      remaining -= (int)vl;
    }

    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
    int32_t lane0 = 0;
    __riscv_vse32_v_i32m1(&lane0, sumv, (size_t)1);
    res64 += (int64_t)lane0;
  }

  return (int)res64;
}
