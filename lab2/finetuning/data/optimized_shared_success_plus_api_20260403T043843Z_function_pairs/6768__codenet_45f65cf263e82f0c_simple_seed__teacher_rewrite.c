/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6768
 * Dataset record id: teacher::codenet_45f65cf263e82f0c_simple_seed::grounded_direct_v1
 * sample_id: codenet_45f65cf263e82f0c_simple_seed
 * split: val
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
int yy(const int *arr, int n, int a, int inf) {
    int i = 0;
    int ans = inf;
    while (i < n) {
        int v = arr[i];
        ans = (v == a && ans == inf) ? i : ans;
        i++;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int yy(const int *arr, int n, int a, int inf)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, a, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            return i + (int)first;
        }
        i += (int)vl;
    }

    return inf;
}
