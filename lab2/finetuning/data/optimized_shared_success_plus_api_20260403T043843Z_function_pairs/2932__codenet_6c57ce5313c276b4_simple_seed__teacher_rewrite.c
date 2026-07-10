/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2932
 * Dataset record id: teacher::codenet_6c57ce5313c276b4_simple_seed::grounded_direct_v1
 * sample_id: codenet_6c57ce5313c276b4_simple_seed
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
int accumulate_year_count(int count, int Y, int base_days, const int *year_bias) {
  count += base_days;
  for (int y = Y + 1; y < 1000; ++y) {
    int is_div3 = (y % 3 == 0);
    count += year_bias[y] + is_div3 * 200 + (1 - is_div3) * 195;
  }
  return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_year_count(int count, int Y, int base_days, const int *year_bias)
{
  count += base_days;

  int start = Y + 1;
  if (start >= 1000) return count;

  int n = 1000 - start;
  int n_div3 = 333 - ((start - 1) / 3);

  int sum_bias = 0;
  if (n > 0) {
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = start;
    int remaining = n;
    while (remaining >= (int)vlmax) {
      vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(year_bias + i), vlmax);
      vsum = __riscv_vadd_vv_i32m1(vsum, vb, vlmax);
      i += (int)vlmax;
      remaining -= (int)vlmax;
    }

    int tail_sum = 0;
    for (int k = 0; k < remaining; ++k) {
      tail_sum += year_bias[i + k];
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t tmp = 0;
    __riscv_vse32_v_i32m1(&tmp, vred, 1);
    sum_bias = (int)tmp + tail_sum;
  }

  count += sum_bias;
  count += 195 * n + 5 * n_div3;
  return count;
}
