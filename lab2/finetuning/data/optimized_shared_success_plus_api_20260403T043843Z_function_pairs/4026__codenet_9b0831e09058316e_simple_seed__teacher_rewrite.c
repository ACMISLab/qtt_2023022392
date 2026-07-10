/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4026
 * Dataset record id: teacher::codenet_9b0831e09058316e_simple_seed::grounded_direct_v1
 * sample_id: codenet_9b0831e09058316e_simple_seed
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
void makePrime(int n, int *isPrime) {
  for (int i = 0; i < n; ++i) {
    isPrime[i] = (i >= 2);
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void makePrime(int n, int *isPrime)
{
  if (n <= 0) return;

  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
    vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
    __riscv_vse32_v_i32m1((int32_t *)(isPrime + i), v1, vl);
    i += (int)vl;
  }

  isPrime[0] = 0;
  if (n > 1) isPrime[1] = 0;
}
