/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4598
 * Dataset record id: teacher::codenet_b2278d13f0a3ddca_variant_b::grounded_direct_v1
 * sample_id: codenet_b2278d13f0a3ddca_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int accumulate_component_postorder_block(
    const float *matrix,
    int rows,
    int cols,
    int start_row,
    int start_col,
    unsigned char *state,
    int *stack,
    unsigned char *next_dir,
    int *postorder,
    float *accum
) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        state[i] = 0;
        accum[i] = 0.0f;
        i++;
    }

    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }

    int start = start_row * cols + start_col;
    if (matrix[start] == 0.0f) {
        return 0;
    }

    int sp = 0;
    int produced = 0;
    stack[0] = start;
    next_dir[0] = 0;
    state[start] = 1;

    while (sp >= 0) {
        int idx = stack[sp];
        int r = idx / cols;
        int c = idx - r * cols;

        if (next_dir[sp] < 4) {
            int dir = (int)next_dir[sp];
            next_dir[sp] = (unsigned char)(dir + 1);

            int nr = r;
            int nc = c;
            if (dir == 0) {
                nr = r - 1;
            } else if (dir == 1) {
                nc = c + 1;
            } else if (dir == 2) {
                nr = r + 1;
            } else {
                nc = c - 1;
            }

            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int nidx = nr * cols + nc;
                if (state[nidx] == 0 && matrix[nidx] != 0.0f) {
                    sp++;
                    stack[sp] = nidx;
                    next_dir[sp] = 0;
                    state[nidx] = 1;
                }
            }
        } else {
            float sum = matrix[idx];
            int nidx;

            if (r > 0) {
                nidx = (r - 1) * cols + c;
                if (state[nidx] == 2) {
                    sum += 0.25f * accum[nidx];
                }
            }
            if (c + 1 < cols) {
                nidx = r * cols + (c + 1);
                if (state[nidx] == 2) {
                    sum += 0.25f * accum[nidx];
                }
            }
            if (r + 1 < rows) {
                nidx = (r + 1) * cols + c;
                if (state[nidx] == 2) {
                    sum += 0.25f * accum[nidx];
                }
            }
            if (c > 0) {
                nidx = r * cols + (c - 1);
                if (state[nidx] == 2) {
                    sum += 0.25f * accum[nidx];
                }
            }

            accum[idx] = sum;
            state[idx] = 2;
            postorder[produced] = idx;
            produced++;
            sp--;
        }
    }

    {
        const int block = 8;
        int base = 0;
        while (base < produced) {
            int end = base + block;
            if (end > produced) {
                end = produced;
            }

            int k = base;
            while (k < end) {
                int idx = postorder[k];
                int r = idx / cols;
                int c = idx - r * cols;
                float mixed = accum[idx];
                int cnt = 1;

                if (c + 1 < cols) {
                    mixed += accum[r * cols + (c + 1)];
                    cnt++;
                }
                if (r + 1 < rows) {
                    mixed += accum[(r + 1) * cols + c];
                    cnt++;
                }

                accum[idx] = mixed / (float)cnt;
                k++;
            }

            base = end;
        }
    }

    return produced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_component_postorder_block(const float *matrix, int rows, int cols, int start_row, int start_col, unsigned char *state, int *stack, unsigned char *next_dir, int *postorder, float *accum)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;

    for (int base = 0; base < total;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - base));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(state + base, vz, vl);
        base += (int)vl;
    }

    for (int base = 0; base < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - base));
        vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(accum + base, vz, vl);
        base += (int)vl;
    }

    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }

    int start = start_row * cols + start_col;
    if (matrix[start] == 0.0f) {
        return 0;
    }

    int sp = 0;
    int produced = 0;
    stack[0] = start;
    next_dir[0] = 0;
    state[start] = 1;

    while (sp >= 0) {
        int idx = stack[sp];
        int r = idx / cols;
        int c = idx - r * cols;

        if (next_dir[sp] < 4) {
            int dir = (int)next_dir[sp];
            next_dir[sp] = (unsigned char)(dir + 1);

            int nr = r;
            int nc = c;
            if (dir == 0) {
                nr = r - 1;
            } else if (dir == 1) {
                nc = c + 1;
            } else if (dir == 2) {
                nr = r + 1;
            } else {
                nc = c - 1;
            }

            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int nidx = nr * cols + nc;
                if (state[nidx] == 0 && matrix[nidx] != 0.0f) {
                    sp++;
                    stack[sp] = nidx;
                    next_dir[sp] = 0;
                    state[nidx] = 1;
                }
            }
        } else {
            float sum = matrix[idx];
            int nidx;

            if (r > 0) {
                nidx = (r - 1) * cols + c;
                if (state[nidx] == 2) {
                    sum += 0.25f * accum[nidx];
                }
            }
            if (c + 1 < cols) {
                nidx = r * cols + (c + 1);
                if (state[nidx] == 2) {
                    sum += 0.25f * accum[nidx];
                }
            }
            if (r + 1 < rows) {
                nidx = (r + 1) * cols + c;
                if (state[nidx] == 2) {
                    sum += 0.25f * accum[nidx];
                }
            }
            if (c > 0) {
                nidx = r * cols + (c - 1);
                if (state[nidx] == 2) {
                    sum += 0.25f * accum[nidx];
                }
            }

            accum[idx] = sum;
            state[idx] = 2;
            postorder[produced] = idx;
            produced++;
            sp--;
        }
    }

    {
        const int block = 8;
        int base = 0;
        while (base < produced) {
            int end = base + block;
            if (end > produced) {
                end = produced;
            }

            int k = base;
            while (k < end) {
                int idx = postorder[k];
                int r = idx / cols;
                int c = idx - r * cols;
                float mixed = accum[idx];
                int cnt = 1;

                if (c + 1 < cols) {
                    mixed += accum[r * cols + (c + 1)];
                    cnt++;
                }
                if (r + 1 < rows) {
                    mixed += accum[(r + 1) * cols + c];
                    cnt++;
                }

                accum[idx] = mixed / (float)cnt;
                k++;
            }

            base = end;
        }
    }

    return produced;
}
