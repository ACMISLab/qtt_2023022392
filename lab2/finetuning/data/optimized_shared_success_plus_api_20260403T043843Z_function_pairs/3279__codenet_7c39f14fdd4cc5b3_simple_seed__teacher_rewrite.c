/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3279
 * Dataset record id: teacher::codenet_7c39f14fdd4cc5b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_7c39f14fdd4cc5b3_simple_seed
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
int zzz(const int *arr, int n, int a){
    int i = 0;
    int ans = -1;
    while (i < n) {
        int cube = arr[i] * arr[i] * arr[i];
        if (cube == a && ans < 0) {
            ans = i;
        }
        i++;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int zzz(const int *arr, int n, int a)
{
    if (n <= 0) return -1;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(&arr[i], vl);
        vint32m1_t v2 = __riscv_vmul_vv_i32m1(v, v, vl);
        vint32m1_t v3 = __riscv_vmul_vv_i32m1(v2, v, vl);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v3, a, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) return i + (int)first;
        i += (int)vl;
    }
    return -1;
}
