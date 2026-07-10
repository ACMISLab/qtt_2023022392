/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5073
 * Dataset record id: teacher::codenet_c72bc3592a31cbd2_variant_b::grounded_direct_v1
 * sample_id: codenet_c72bc3592a31cbd2_variant_b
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
int build_hidden_influence_map(const char *word, int len, char hidden[], int rows, int cols, int influence[rows][cols]) {
    if (!word || !hidden || !influence || len < 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int br = 0; br < rows; br += 4) {
        for (int bc = 0; bc < cols; bc += 4) {
            for (int r = br; r < br + 4 && r < rows; ++r) {
                for (int c = bc; c < bc + 4 && c < cols; ++c) {
                    influence[r][c] = 0;
                }
            }
        }
    }

    const unsigned char *base = (const unsigned char *)word;
    int total = 0;
    int processed = 0;

    for (int i = 0; i < len; ++i) {
        if (base[i] == '\0') {
            break;
        }

        hidden[i] = '_';
        ++processed;

        int r = (int)((base[i] + (unsigned int)(i * 13)) % (unsigned int)rows);
        int c = (int)((base[i] * 3u + (unsigned int)i) % (unsigned int)cols);

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int weight = (dr == 0 && dc == 0) ? 4 : ((dr == 0 || dc == 0) ? 2 : 1);
                influence[rr][cc] += weight;
                total += weight;
            }
        }

        if (i > 0) {
            int pr = (int)((base[i - 1] + (unsigned int)((i - 1) * 13)) % (unsigned int)rows);
            int pc = (int)((base[i - 1] * 3u + (unsigned int)(i - 1)) % (unsigned int)cols);
            int rr = pr;
            int cc = pc;

            for (int step = 0; step < rows + cols; ++step) {
                influence[rr][cc] += 1;
                total += 1;

                if (rr == r && cc == c) {
                    break;
                }

                if (rr < r) {
                    ++rr;
                } else if (rr > r) {
                    --rr;
                }

                if (cc < c) {
                    ++cc;
                } else if (cc > c) {
                    --cc;
                }
            }
        }
    }

    for (int i = processed; i < len; ++i) {
        hidden[i] = '_';
    }
    hidden[len] = '\0';

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_hidden_influence_map(const char *word, int len, char hidden[], int rows, int cols, int influence[rows][cols])
{
    if (!word || !hidden || !influence || len < 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&influence[r][c], vz, vl);
            c += (int)vl;
        }
    }

    const unsigned char *base = (const unsigned char *)word;
    int total = 0;
    int processed = 0;

    for (int i = 0; i < len; ++i) {
        if (base[i] == '\0') {
            break;
        }

        hidden[i] = '_';
        ++processed;

        int r = (int)((base[i] + (unsigned int)(i * 13)) % (unsigned int)rows);
        int c = (int)((base[i] * 3u + (unsigned int)i) % (unsigned int)cols);

        int rr_begin = r - 1;
        if (rr_begin < 0) {
            rr_begin = 0;
        }
        int rr_end = r + 1;
        if (rr_end >= rows) {
            rr_end = rows - 1;
        }

        for (int rr = rr_begin; rr <= rr_end; ++rr) {
            int cc_begin = c - 1;
            if (cc_begin < 0) {
                cc_begin = 0;
            }
            int cc_end = c + 1;
            if (cc_end >= cols) {
                cc_end = cols - 1;
            }

            int span = cc_end - cc_begin + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)span);
            vint32m1_t v = __riscv_vle32_v_i32m1(&influence[rr][cc_begin], vl);

            v = __riscv_vadd_vx_i32m1(v, 1, vl);
            total += span;

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t m_center =
                __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)(c - cc_begin), vl);
            v = __riscv_vadd_vx_i32m1_m(m_center, v, 1, vl);
            total += 1;

            if (rr == r) {
                v = __riscv_vadd_vx_i32m1(v, 1, vl);
                total += span;
                v = __riscv_vadd_vx_i32m1_m(m_center, v, 1, vl);
                total += 1;
            }

            __riscv_vse32_v_i32m1(&influence[rr][cc_begin], v, vl);
        }

        if (i > 0) {
            int pr = (int)((base[i - 1] + (unsigned int)((i - 1) * 13)) % (unsigned int)rows);
            int pc = (int)((base[i - 1] * 3u + (unsigned int)(i - 1)) % (unsigned int)cols);
            int rr = pr;
            int cc = pc;

            for (int step = 0; step < rows + cols; ++step) {
                influence[rr][cc] += 1;
                total += 1;

                if (rr == r && cc == c) {
                    break;
                }

                if (rr < r) {
                    ++rr;
                } else if (rr > r) {
                    --rr;
                }

                if (cc < c) {
                    ++cc;
                } else if (cc > c) {
                    --cc;
                }
            }
        }
    }

    for (int i = processed; i < len; ++i) {
        hidden[i] = '_';
    }
    hidden[len] = '\0';

    return total;
}
