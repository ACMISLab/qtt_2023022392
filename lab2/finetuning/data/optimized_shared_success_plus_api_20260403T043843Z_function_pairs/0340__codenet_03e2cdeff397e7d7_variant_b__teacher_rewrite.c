/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0340
 * Dataset record id: teacher::codenet_03e2cdeff397e7d7_variant_b::grounded_direct_v1
 * sample_id: codenet_03e2cdeff397e7d7_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int gather_neighborhood_peaks(const int *matrix, int rows, int cols, int min_sum, int *selected) {
    int count = 0;
    if (!matrix || !selected || rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *prev = matrix + (r - 1) * cols;
        const int *curr = matrix + r * cols;
        const int *next = matrix + (r + 1) * cols;

        for (int c = 1; c < cols - 1; ++c) {
            int neighborhood_sum =
                prev[c - 1] + prev[c] + prev[c + 1] +
                curr[c - 1] + curr[c] + curr[c + 1] +
                next[c - 1] + next[c] + next[c + 1];

            if (neighborhood_sum >= min_sum &&
                curr[c] > curr[c - 1] &&
                curr[c] >= curr[c + 1]) {
                selected[count++] = r * cols + c;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gather_neighborhood_peaks(const int *matrix, int rows, int cols, int min_sum, int *selected)
{
    int count = 0;
    if (!matrix || !selected || rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *prev = matrix + (r - 1) * cols;
        const int *curr = matrix + r * cols;
        const int *next = matrix + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t p0 = __riscv_vle32_v_i32m1(prev + (c - 1), vl);
            vint32m1_t p1 = __riscv_vle32_v_i32m1(prev + c, vl);
            vint32m1_t p2 = __riscv_vle32_v_i32m1(prev + (c + 1), vl);
            vint32m1_t c0 = __riscv_vle32_v_i32m1(curr + (c - 1), vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1(curr + c, vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1(curr + (c + 1), vl);
            vint32m1_t n0 = __riscv_vle32_v_i32m1(next + (c - 1), vl);
            vint32m1_t n1 = __riscv_vle32_v_i32m1(next + c, vl);
            vint32m1_t n2 = __riscv_vle32_v_i32m1(next + (c + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

            vbool32_t m_sum = __riscv_vmsge_vx_i32m1_b32(sum, min_sum, vl);
            vbool32_t m_left = __riscv_vmsgt_vv_i32m1_b32(c1, c0, vl);
            vbool32_t m_right = __riscv_vmsge_vv_i32m1_b32(c1, c2, vl);
            vbool32_t mask = __riscv_vmand_mm_b32(m_sum, m_left, vl);
            mask = __riscv_vmand_mm_b32(mask, m_right, vl);

            size_t nhits = __riscv_vcpop_m_b32(mask, vl);
            if (nhits) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(r * cols + c), vl);
                vuint32m1_t packed = __riscv_vcompress_vm_u32m1(idx, mask, vl);
                size_t vl_out = __riscv_vsetvl_e32m1(nhits);
                __riscv_vse32_v_u32m1((uint32_t *)(selected + count), packed, vl_out);
                count += (int)nhits;
            }

            c += (int)vl;
        }
    }

    return count;
}
