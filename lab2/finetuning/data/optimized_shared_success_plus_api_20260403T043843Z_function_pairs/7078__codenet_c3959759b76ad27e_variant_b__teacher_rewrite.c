/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7078
 * Dataset record id: teacher::codenet_c3959759b76ad27e_variant_b::grounded_direct_v1
 * sample_id: codenet_c3959759b76ad27e_variant_b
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
void bead_column_neighborhood(const int *a, int len, int max_height, int row_radius, unsigned char *beads, int *score) {
    int i, j, r, c;

    if (!a || !beads || !score || len <= 0 || max_height <= 0) {
        return;
    }
    if (row_radius < 0) {
        row_radius = 0;
    }

    for (i = 0; i < len; ++i) {
        for (j = 0; j < max_height; ++j) {
            beads[i * max_height + j] = 0;
        }
    }

    for (i = 0; i < len; ++i) {
        int h = a[i];
        if (h < 0) {
            h = 0;
        } else if (h > max_height) {
            h = max_height;
        }

        for (j = 0; j < h; ++j) {
            beads[i * max_height + j] = 1;
        }
    }

    for (j = 0; j < max_height; ++j) {
        int cnt = 0;
        for (i = 0; i < len; ++i) {
            cnt += beads[i * max_height + j] ? 1 : 0;
        }
        for (i = 0; i < len; ++i) {
            beads[i * max_height + j] = 0;
        }
        for (i = len - cnt; i < len; ++i) {
            beads[i * max_height + j] = 1;
        }
    }

    for (i = 0; i < len; ++i) {
        int top = i - row_radius;
        int bottom = i + row_radius;
        if (top < 0) {
            top = 0;
        }
        if (bottom >= len) {
            bottom = len - 1;
        }

        for (j = 0; j < max_height; ++j) {
            int left = j - 1;
            int right = j + 1;
            int sum = 0;

            if (left < 0) {
                left = 0;
            }
            if (right >= max_height) {
                right = max_height - 1;
            }

            for (r = top; r <= bottom; ++r) {
                int base = r * max_height;
                for (c = left; c <= right; ++c) {
                    sum += beads[base + c];
                }
            }

            score[i * max_height + j] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bead_column_neighborhood(const int *a, int len, int max_height, int row_radius, unsigned char *beads, int *score) {
    int i, j, r;

    if (!a || !beads || !score || len <= 0 || max_height <= 0) {
        return;
    }
    if (row_radius < 0) {
        row_radius = 0;
    }

    {
        size_t total = (size_t)len * (size_t)max_height;
        size_t off = 0;
        while (off < total) {
            size_t vl = __riscv_vsetvl_e8m1(total - off);
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1(beads + off, vz, vl);
            off += vl;
        }
    }

    for (i = 0; i < len; ++i) {
        int h = a[i];
        if (h < 0) {
            h = 0;
        } else if (h > max_height) {
            h = max_height;
        }

        unsigned char *row = beads + (ptrdiff_t)i * max_height;
        int k = 0;
        while (k < h) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(h - k));
            vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vse8_v_u8m1(row + k, vone, vl);
            k += (int)vl;
        }
    }

    for (j = 0; j < max_height; ++j) {
        int cnt = 0;
        for (i = 0; i < len; ++i) {
            cnt += beads[(ptrdiff_t)i * max_height + j] ? 1 : 0;
        }
        for (i = 0; i < len; ++i) {
            beads[(ptrdiff_t)i * max_height + j] = 0;
        }
        for (i = len - cnt; i < len; ++i) {
            if (i >= 0) {
                beads[(ptrdiff_t)i * max_height + j] = 1;
            }
        }
    }

    for (i = 0; i < len; ++i) {
        int top = i - row_radius;
        int bottom = i + row_radius;
        if (top < 0) {
            top = 0;
        }
        if (bottom >= len) {
            bottom = len - 1;
        }

        int *score_row = score + (ptrdiff_t)i * max_height;
        {
            int jj = 0;
            while (jj < max_height) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(max_height - jj));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(score_row + jj), vz, vl);
                jj += (int)vl;
            }
        }

        for (r = top; r <= bottom; ++r) {
            const unsigned char *brow = beads + (ptrdiff_t)r * max_height;

            if (max_height == 1) {
                score_row[0] += (int)brow[0];
                continue;
            }

            score_row[0] += (int)brow[0] + (int)brow[1];
            score_row[max_height - 1] += (int)brow[max_height - 2] + (int)brow[max_height - 1];

            if (max_height <= 2) {
                continue;
            }

            int col = 1;
            while (col < max_height - 1) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)((max_height - 1) - col));

                vuint8m1_t vl8 = __riscv_vle8_v_u8m1(brow + col - 1, vl);
                vuint8m1_t vm8 = __riscv_vle8_v_u8m1(brow + col, vl);
                vuint8m1_t vr8 = __riscv_vle8_v_u8m1(brow + col + 1, vl);

                vuint16m2_t vl16 = __riscv_vwaddu_vx_u16m2(vl8, 0, vl);
                vuint16m2_t vm16 = __riscv_vwaddu_vx_u16m2(vm8, 0, vl);
                vuint16m2_t vr16 = __riscv_vwaddu_vx_u16m2(vr8, 0, vl);

                vuint32m4_t vl32 = __riscv_vwaddu_vx_u32m4(vl16, 0, vl);
                vuint32m4_t vm32 = __riscv_vwaddu_vx_u32m4(vm16, 0, vl);
                vuint32m4_t vr32 = __riscv_vwaddu_vx_u32m4(vr16, 0, vl);

                vuint32m4_t vsum = __riscv_vadd_vv_u32m4(vl32, vm32, vl);
                vsum = __riscv_vadd_vv_u32m4(vsum, vr32, vl);

                vuint32m4_t vcur = __riscv_vle32_v_u32m4((const uint32_t *)(score_row + col), vl);
                vcur = __riscv_vadd_vv_u32m4(vcur, vsum, vl);
                __riscv_vse32_v_u32m4((uint32_t *)(score_row + col), vcur, vl);

                col += (int)vl;
            }
        }
    }
}
