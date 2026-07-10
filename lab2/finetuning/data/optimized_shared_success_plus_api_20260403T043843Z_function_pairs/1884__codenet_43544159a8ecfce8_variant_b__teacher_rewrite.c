/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1884
 * Dataset record id: teacher::codenet_43544159a8ecfce8_variant_b::grounded_direct_v1
 * sample_id: codenet_43544159a8ecfce8_variant_b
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
void build_local_transition_matrix(const unsigned char *pattern, int size, int window, int matrix[256][256]) {
    int last_pos[256];
    int i, prev, ch, dist;
    int br, bc, r, c;

    if (matrix == 0) {
        return;
    }
    if (window < 1) {
        window = 1;
    }

    for (i = 0; i < 256; ++i) {
        last_pos[i] = -1;
    }

    for (br = 0; br < 256; br += 16) {
        for (bc = 0; bc < 256; bc += 16) {
            for (r = br; r < br + 16; ++r) {
                for (c = bc; c < bc + 16; ++c) {
                    matrix[r][c] = 0;
                }
            }
        }
    }

    if (pattern == 0 || size <= 0) {
        return;
    }

    for (i = 0; i < size; ++i) {
        ch = (int)pattern[i];
        for (prev = 0; prev < 256; ++prev) {
            if (last_pos[prev] >= 0) {
                dist = i - last_pos[prev];
                if (dist <= window) {
                    matrix[ch][prev] += (window - dist + 1);
                }
            }
        }
        last_pos[ch] = i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_local_transition_matrix(const unsigned char *pattern, int size, int window, int matrix[256][256])
{
    int last_pos[256];
    int i, prev, ch;
    int r, c;

    if (matrix == 0) {
        return;
    }
    if (window < 1) {
        window = 1;
    }

    for (i = 0; i < 256; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)&last_pos[i], vneg1, vl);
        i += (int)vl;
    }

    for (r = 0; r < 256; ++r) {
        for (c = 0; c < 256; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&matrix[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    if (pattern == 0 || size <= 0) {
        return;
    }

    for (i = 0; i < size; ++i) {
        int base = window - i + 1;
        int min_lp = i - window;
        if (min_lp < 0) {
            min_lp = 0;
        }
        ch = (int)pattern[i];

        for (prev = 0; prev < 256; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - prev));
            vint32m1_t vlp = __riscv_vle32_v_i32m1((const int32_t *)&last_pos[prev], vl);
            vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vlp, min_lp, vl);
            vint32m1_t vinc = __riscv_vadd_vx_i32m1(vlp, base, vl);
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&matrix[ch][prev], vl);
            vrow = __riscv_vadd_vv_i32m1_m(m, vrow, vinc, vl);
            __riscv_vse32_v_i32m1((int32_t *)&matrix[ch][prev], vrow, vl);
            prev += (int)vl;
        }

        last_pos[ch] = i;
    }
}
