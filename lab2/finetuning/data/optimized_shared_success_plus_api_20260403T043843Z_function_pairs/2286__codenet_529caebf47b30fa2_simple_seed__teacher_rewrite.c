/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2286
 * Dataset record id: teacher::codenet_529caebf47b30fa2_simple_seed::grounded_direct_v1
 * sample_id: codenet_529caebf47b30fa2_simple_seed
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
int simple_seed_retry(const int *p_a, int *out, int n, int x) {
    int i = 0;
    int valid = 0;
    int scale = 100 + x;
    while (i < n) {
        int target = *(p_a + i);
        int res = (target * 100) / scale;
        int tmp = (res * scale) / 100;
        int ok = (tmp == target);
        *(out + i) = ok ? res : 0;
        valid += ok;
        ++i;
    }
    return valid;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_retry(const int *p_a, int *out, int n, int x)
{
    if (n <= 0) {
        return 0;
    }

    int scale = 100 + x;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vtarget = __riscv_vle32_v_i32m1((const int32_t *)(p_a + i), vl);
        vint32m1_t vres =
            __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vtarget, 100, vl), scale, vl);
        vint32m1_t vtmp =
            __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vres, scale, vl), 100, vl);

        vbool32_t ok = __riscv_vmseq_vv_i32m1_b32(vtmp, vtarget, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, vres, ok, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, ok, vl);
        vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(
        vcount, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
