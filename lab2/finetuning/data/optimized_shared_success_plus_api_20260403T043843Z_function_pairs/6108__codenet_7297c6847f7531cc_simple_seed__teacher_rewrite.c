/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6108
 * Dataset record id: teacher::codenet_7297c6847f7531cc_simple_seed::whitelist_strict_v1
 * sample_id: codenet_7297c6847f7531cc_simple_seed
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
int issqrt(const int *arr, int n, int d) {
    int result = 0;
    for (int i = 0; i < n; ++i) {
        result = (arr[i] * arr[i] == d) ? arr[i] : result;
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int issqrt(const int *arr, int n, int d)
{
    int result = 0;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1(arr + i, vl);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(va, va, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vsq, d, vl);

        size_t cnt = __riscv_vcpop_m_b32(m, vl);
        if (cnt != 0) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(va, m, vl);
            size_t vlp = __riscv_vsetvl_e32m1(cnt);
            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(packed, cnt - 1, vlp);
            result = __riscv_vmv_x_s_i32m1_i32(vlast);
        }

        i += (int)vl;
    }
    return result;
}
