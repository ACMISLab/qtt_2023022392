/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4025
 * Dataset record id: teacher::codenet_9b066f758b4fbba9_simple_seed::grounded_direct_v1
 * sample_id: codenet_9b066f758b4fbba9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
long long codenet_simple_seed_fp_v1_simple_seed(float *restrict A, int n, int g, long long cnt_init) {
  extern double ceil(double);
  extern double pow(double, double);

  long long cnt = cnt_init;
  if (!A || n <= 0 || g <= 0) return cnt;

  const long long limit = (long long)ceil(pow((double)n, 1.5)) - 1;

  for (int i = g; i < n; ++i) {
    float v = A[i];
    int j = i - g;
    while (j >= 0 && A[j] > v) {
      A[j + g] = A[j];
      j -= g;
      if (cnt < limit) cnt++;
      A[j + g] = v;
    }
  }

  return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long codenet_simple_seed_fp_v1_simple_seed(float *restrict A, int n, int g, long long cnt_init)
{
double ceil(double);
double pow(double, double);

  long long cnt = cnt_init;
  if (!A || n <= 0 || g <= 0) return cnt;

  const long long limit = (long long)ceil(pow((double)n, 1.5)) - 1;

  if (g != 1) {
    for (int i = g; i < n; ++i) {
      float v = A[i];
      int j = i - g;
      while (j >= 0 && A[j] > v) {
        A[j + g] = A[j];
        j -= g;
        if (cnt < limit) cnt++;
      }
      A[j + g] = v;
    }
    return cnt;
  }

  for (int i = 1; i < n; ++i) {
    float v = A[i];
    int j = i - 1;

    while (j >= 0 && A[j] > v) {
      --j;
      if (cnt < limit) cnt++;
    }

    int insert = j + 1;
    if (insert != i) {
      int remaining = i - insert;
      int k = i - 1;
      while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        int start = k - (int)vl + 1;
        vfloat32m1_t tmp = __riscv_vle32_v_f32m1(A + start, vl);
        __riscv_vse32_v_f32m1(A + start + 1, tmp, vl);
        k -= (int)vl;
        remaining -= (int)vl;
      }
      A[insert] = v;
    }
  }

  return cnt;
}
