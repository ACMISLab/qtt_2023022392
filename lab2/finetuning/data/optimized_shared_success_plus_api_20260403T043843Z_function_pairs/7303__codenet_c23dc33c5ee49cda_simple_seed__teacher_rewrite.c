/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7303
 * Dataset record id: teacher::codenet_c23dc33c5ee49cda_simple_seed::grounded_direct_v1
 * sample_id: codenet_c23dc33c5ee49cda_simple_seed
 * split: test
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
int solve(const int *arr, int len, int n) {
  int cnt = 0;
  int ans = -1;
  for (int i = 0; i < len; ++i) {
    int tmp = arr[i];
    int hit = tmp > 1;
    cnt += hit;
    if (hit && cnt == n && ans == -1) ans = tmp;
  }
  return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *arr, int len, int n)
{
    if (len <= 0 || n <= 0) return -1;

    int cnt = 0;
    int i = 0;

    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);

        size_t hits = __riscv_vcpop_m_b32(m, vl);

        int next_cnt = cnt + (int)hits;
        if (next_cnt < n) {
            cnt = next_cnt;
            i += (int)vl;
            continue;
        }

        size_t k = (size_t)(n - cnt - 1);
        vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m, vl);
        size_t vl_hits = __riscv_vsetvl_e32m1(hits);
        vint32m1_t vpick = __riscv_vslidedown_vx_i32m1(packed, k, vl_hits);
        return __riscv_vmv_x_s_i32m1_i32(vpick);
    }

    return -1;
}
