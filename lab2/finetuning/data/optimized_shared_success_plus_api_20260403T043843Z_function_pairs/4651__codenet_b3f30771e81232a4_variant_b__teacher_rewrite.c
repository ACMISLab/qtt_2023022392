/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4651
 * Dataset record id: teacher::codenet_b3f30771e81232a4_variant_b::grounded_direct_v1
 * sample_id: codenet_b3f30771e81232a4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int check_stencil_blocks(const int *matrix, int rows, int cols, const int *divisors, int divisor_count)
{
    if (matrix == 0 || divisors == 0 || rows < 3 || cols < 3 || divisor_count <= 0) {
        return 0;
    }

    int pos = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int neighborhood_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols;
                neighborhood_sum += row_ptr[c - 1];
                neighborhood_sum += row_ptr[c];
                neighborhood_sum += row_ptr[c + 1];
            }

            int d = divisors[pos % divisor_count];
            if (d == 0 || neighborhood_sum % d != 0) {
                return 0;
            }
            ++pos;
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_stencil_blocks(const int *matrix, int rows, int cols, const int *divisors, int divisor_count)
{
    if (matrix == 0 || divisors == 0 || rows < 3 || cols < 3 || divisor_count <= 0) {
        return 0;
    }

    int pos = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols;
                const vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (c - 1)), vl);
                const vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                const vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (c + 1)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v2, vl);
            }

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vid, (uint32_t)pos, vl);
            const vuint32m1_t vidx = __riscv_vremu_vx_u32m1(vpos, (uint32_t)divisor_count, vl);
            const vuint32m1_t vbytes = __riscv_vsll_vx_u32m1(vidx, 2, vl);

            const vint32m1_t vdiv = __riscv_vloxei32_v_i32m1((const int32_t *)divisors, vbytes, vl);
            const vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vdiv, 0, vl);
            const vbool32_t mnz = __riscv_vmnot_m_b32(mzero, vl);

            const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            const vint32m1_t vdiv_safe = __riscv_vmerge_vvm_i32m1(vdiv, vone, mzero, vl);

            const vint32m1_t vrem = __riscv_vrem_vv_i32m1(vsum, vdiv_safe, vl);
            const vbool32_t mrem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            const vbool32_t mok = __riscv_vmand_mm_b32(mnz, mrem0, vl);

            if (__riscv_vcpop_m_b32(mok, vl) != vl) {
                return 0;
            }

            pos += (int)vl;
            c += (int)vl;
        }
    }

    return 1;
}
