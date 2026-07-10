/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6174
 * Dataset record id: teacher::codenet_9ebd65fbabe99b40_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9ebd65fbabe99b40_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int compute_column_majority_sum(const int *table, int r, int c) {
    int total = 0;
    for (int col = 0; col < c; ++col) {
        int ones = 0;
        for (int row = 0; row < r; ++row) {
            ones += (*(table + row * c + col) != 0);
        }
        total += (ones > (r - ones)) ? ones : (r - ones);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_column_majority_sum(const int *table, int r, int c)
{
    if (r <= 0 || c <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vbool32_t mall = __riscv_vmseq_vv_u32m1_b32(vid, vid, vlmax);

    int col0 = 0;
    while (col0 < c) {
        int remaining = c - col0;
        vbool32_t mvalid;
        if ((size_t)remaining >= vlmax) {
            mvalid = mall;
        } else {
            mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
        }

        vint32m1_t vones = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int row = 0; row < r; ++row) {
            size_t row_off = (size_t)row * (size_t)c + (size_t)col0;
            const int32_t *row_ptr = (const int32_t *)table + row_off;

            vint32m1_t v = __riscv_vle32_v_i32m1_m(mvalid, row_ptr, vlmax);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
            vbool32_t madd = __riscv_vmand_mm_b32(mnz, mvalid, vlmax);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, madd, vlmax);
            vones = __riscv_vadd_vv_i32m1(vones, inc, vlmax);
        }

        vint32m1_t vzeros = __riscv_vrsub_vx_i32m1(vones, r, vlmax);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vones, vzeros, vlmax);

        vtotal = __riscv_vadd_vv_i32m1_m(mvalid, vtotal, vmaj, vlmax);

        col0 += (int)vlmax;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, vsum, 1);
    return (int)out;
}
