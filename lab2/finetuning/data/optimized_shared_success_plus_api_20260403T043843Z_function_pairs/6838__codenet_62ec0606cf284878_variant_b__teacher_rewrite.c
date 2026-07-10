/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6838
 * Dataset record id: teacher::codenet_62ec0606cf284878_variant_b::grounded_direct_v1
 * sample_id: codenet_62ec0606cf284878_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int accumulate_height_blocks(const int *a, int len, int max_rows, int *matrix, int stride)
{
    int peak = 0;
    int r, c;

    if (a == 0 || matrix == 0 || len <= 0 || max_rows <= 0 || stride < len) {
        return -1;
    }

    for (c = 0; c < len; ++c) {
        int v = a[c];
        if (v > peak) {
            peak = v;
        }
    }

    if (peak < 0) {
        peak = 0;
    }
    if (peak > max_rows) {
        peak = max_rows;
    }

    for (r = 0; r < max_rows; ++r) {
        int *row = matrix + r * stride;
        for (c = 0; c < len; ++c) {
            row[c] = 0;
        }
    }

    for (c = 0; c < len; ++c) {
        int h = a[c];
        if (h < 0) {
            h = 0;
        }
        if (h > peak) {
            h = peak;
        }

        for (r = 0; r < h; ++r) {
            int left = 0;
            int right = 0;

            if (c > 0 && a[c - 1] > r) {
                left = 1;
            }
            if (c + 1 < len && a[c + 1] > r) {
                right = 1;
            }

            matrix[r * stride + c] = 1 + left + right;
        }
    }

    for (r = 1; r < peak; ++r) {
        int *row = matrix + r * stride;
        int *prev = matrix + (r - 1) * stride;
        for (c = 1; c < len; ++c) {
            row[c] = row[c] + row[c - 1] + prev[c] + prev[c - 1];
        }
    }

    return peak;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_height_blocks(const int *a, int len, int max_rows, int *matrix, int stride)
{
    int peak = 0;

    if (a == 0 || matrix == 0 || len <= 0 || max_rows <= 0 || stride < len) {
        return -1;
    }

    for (int c = 0; c < len; ++c) {
        int v = a[c];
        if (v > peak) {
            peak = v;
        }
    }

    if (peak < 0) {
        peak = 0;
    }
    if (peak > max_rows) {
        peak = max_rows;
    }

    for (int r = 0; r < max_rows; ++r) {
        int *row = matrix + r * stride;
        int c = 0;
        while (c < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row + c, vzero, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < peak; ++r) {
        int *row = matrix + r * stride;

        if (len == 1) {
            if (a[0] > r) {
                row[0] = 1;
            }
            continue;
        }

        if (a[0] > r) {
            int right = (a[1] > r) ? 1 : 0;
            row[0] = 1 + right;
        }

        int c = 1;
        while (c < len - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((len - 1) - c));
            vint32m1_t vc = __riscv_vle32_v_i32m1(a + c, vl);
            vint32m1_t vlft = __riscv_vle32_v_i32m1(a + c - 1, vl);
            vint32m1_t vrgt = __riscv_vle32_v_i32m1(a + c + 1, vl);

            vbool32_t m_center = __riscv_vmsgt_vx_i32m1_b32(vc, r, vl);
            vbool32_t m_left = __riscv_vmsgt_vx_i32m1_b32(vlft, r, vl);
            vbool32_t m_right = __riscv_vmsgt_vx_i32m1_b32(vrgt, r, vl);
            m_left = __riscv_vmand_mm_b32(m_left, m_center, vl);
            m_right = __riscv_vmand_mm_b32(m_right, m_center, vl);

            vint32m1_t out = __riscv_vmv_v_x_i32m1(0, vl);
            out = __riscv_vmerge_vxm_i32m1(out, 1, m_center, vl);

            vint32m1_t add = __riscv_vmv_v_x_i32m1(0, vl);
            add = __riscv_vmerge_vxm_i32m1(add, 1, m_left, vl);
            out = __riscv_vadd_vv_i32m1(out, add, vl);

            add = __riscv_vmv_v_x_i32m1(0, vl);
            add = __riscv_vmerge_vxm_i32m1(add, 1, m_right, vl);
            out = __riscv_vadd_vv_i32m1(out, add, vl);

            __riscv_vse32_v_i32m1(row + c, out, vl);
            c += (int)vl;
        }

        if (a[len - 1] > r) {
            int left = (a[len - 2] > r) ? 1 : 0;
            row[len - 1] = 1 + left;
        }
    }

    for (int r = 1; r < peak; ++r) {
        int *row = matrix + r * stride;
        int *prev = matrix + (r - 1) * stride;
        for (int c = 1; c < len; ++c) {
            row[c] = row[c] + row[c - 1] + prev[c] + prev[c - 1];
        }
    }

    return peak;
}
