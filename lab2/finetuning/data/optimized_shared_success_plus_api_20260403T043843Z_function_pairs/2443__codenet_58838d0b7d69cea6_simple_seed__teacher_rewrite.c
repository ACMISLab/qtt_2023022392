/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2443
 * Dataset record id: teacher::codenet_58838d0b7d69cea6_simple_seed::grounded_direct_v1
 * sample_id: codenet_58838d0b7d69cea6_simple_seed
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
int is_prime_with_sosu(int x, const int *sosu, int sosu_len) {
    int result = 1;
    int decided = 0;
    for (int i = 0; i < sosu_len; ++i) {
        int s = sosu[i];
        if (!decided && (long long)s * (long long)s > (long long)x) {
            decided = 1;
        }
        if (!decided && s != 0 && x % s == 0) {
            result = 0;
            decided = 1;
        }
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_with_sosu(int x, const int *sosu, int sosu_len)
{
    int result = 1;
    for (int i = 0; i < sosu_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(sosu_len - i));
        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(sosu + i), vl);

        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vs, vs, vl);
        vint64m2_t vx64 = __riscv_vmv_v_x_i64m2((int64_t)x, vl);
        vbool32_t msq = __riscv_vmslt_vv_i64m2_b32(vx64, vprod, vl);

        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vs_safe = __riscv_vmerge_vvm_i32m1(vone, vs, mnz, vl);
        vint32m1_t vx32 = __riscv_vmv_v_x_i32m1(x, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vx32, vs_safe, vl);
        vbool32_t mdiv0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vbool32_t mdiv = __riscv_vmand_mm_b32(mdiv0, mnz, vl);

        vbool32_t mevent = __riscv_vmor_mm_b32(msq, mdiv, vl);
        long first = __riscv_vfirst_m_b32(mevent, vl);
        if (first >= 0) {
            vint32m1_t vs_first = __riscv_vslidedown_vx_i32m1(vs, (size_t)first, vl);
            int s = (int)__riscv_vmv_x_s_i32m1_i32(vs_first);
            if ((long long)s * (long long)s > (long long)x) {
                break;
            }
            if (s != 0 && x % s == 0) {
                result = 0;
                break;
            }
        }

        i += (int)vl;
    }

    return result;
}
