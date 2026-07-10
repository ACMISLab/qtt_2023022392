/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4874
 * Dataset record id: teacher::codenet_bee3c37614994113_variant_b::grounded_direct_v1
 * sample_id: codenet_bee3c37614994113_variant_b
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
int max_unique_block_window_sum(const int *matrix, int rows, int cols, int window_w, int block_h, int value_limit, int *numsSet, int *rowBest) {
    if (matrix == 0 || numsSet == 0 || rowBest == 0 || rows <= 0 || cols <= 0 || window_w <= 0 || block_h <= 0 || value_limit < 0) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int v = 0;
        while (v <= value_limit) {
            numsSet[v] = 0;
            v++;
        }

        int left = 0;
        int right = 0;
        int windowSum = 0;
        int bestRow = 0;
        int hasFullWindow = 0;

        while (right < cols) {
            int num = matrix[r * cols + right];

            if (num < 0 || num > value_limit) {
                while (left < right) {
                    int old = matrix[r * cols + left];
                    if (old >= 0 && old <= value_limit && numsSet[old] > 0) {
                        numsSet[old]--;
                        windowSum -= old;
                    }
                    left++;
                }
                left = right + 1;
                right++;
                continue;
            }

            while (left <= right && (numsSet[num] != 0 || (right - left + 1) > window_w)) {
                int old = matrix[r * cols + left];
                if (old >= 0 && old <= value_limit && numsSet[old] > 0) {
                    numsSet[old]--;
                    windowSum -= old;
                }
                left++;
            }

            numsSet[num]++;
            windowSum += num;

            if (right - left + 1 == window_w) {
                if (!hasFullWindow || windowSum > bestRow) {
                    bestRow = windowSum;
                }
                hasFullWindow = 1;
            }

            right++;
        }

        rowBest[r] = hasFullWindow ? bestRow : 0;
        r++;
    }

    if (block_h > rows) {
        block_h = rows;
    }

    int i = 0;
    int blockSum = 0;
    while (i < block_h) {
        blockSum += rowBest[i];
        i++;
    }

    int bestBlock = blockSum;
    while (i < rows) {
        blockSum += rowBest[i];
        blockSum -= rowBest[i - block_h];
        if (blockSum > bestBlock) {
            bestBlock = blockSum;
        }
        i++;
    }

    return bestBlock;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_unique_block_window_sum(const int *matrix, int rows, int cols, int window_w, int block_h, int value_limit, int *numsSet, int *rowBest)
{
    if (matrix == 0 || numsSet == 0 || rowBest == 0 || rows <= 0 || cols <= 0 || window_w <= 0 || block_h <= 0 || value_limit < 0) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int clear_n = value_limit + 1;
        int clear_off = 0;
        while (clear_n > 0) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)clear_n);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(numsSet + clear_off, vz, vl);
            clear_off += (int)vl;
            clear_n -= (int)vl;
        }

        const int *row_ptr = matrix + r * cols;
        int left = 0;
        int right = 0;
        int windowSum = 0;
        int bestRow = 0;
        int hasFullWindow = 0;

        while (right < cols) {
            int num = row_ptr[right];

            if (num < 0 || num > value_limit) {
                while (left < right) {
                    int old = row_ptr[left];
                    if (old >= 0 && old <= value_limit && numsSet[old] > 0) {
                        numsSet[old]--;
                        windowSum -= old;
                    }
                    left++;
                }
                left = right + 1;
                right++;
                continue;
            }

            while (left <= right && (numsSet[num] != 0 || (right - left + 1) > window_w)) {
                int old = row_ptr[left];
                if (old >= 0 && old <= value_limit && numsSet[old] > 0) {
                    numsSet[old]--;
                    windowSum -= old;
                }
                left++;
            }

            numsSet[num]++;
            windowSum += num;

            if (right - left + 1 == window_w) {
                if (!hasFullWindow || windowSum > bestRow) {
                    bestRow = windowSum;
                }
                hasFullWindow = 1;
            }

            right++;
        }

        rowBest[r] = hasFullWindow ? bestRow : 0;
        r++;
    }

    if (block_h > rows) {
        block_h = rows;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    int i = 0;
    int remaining = block_h;
    while (remaining > 0) {
        unsigned chunk = (unsigned)remaining < (unsigned)vlmax ? (unsigned)remaining : (unsigned)vlmax;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, rowBest + i, vlmax);
        vint32m1_t v_masked = __riscv_vmerge_vvm_i32m1(v, vzero, m_active, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v_masked, vlmax);
        i += (int)chunk;
        remaining -= (int)chunk;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int blockSum = 0;
    __riscv_vse32_v_i32m1(&blockSum, red, 1);

    int bestBlock = blockSum;
    while (i < rows) {
        blockSum += rowBest[i];
        blockSum -= rowBest[i - block_h];
        if (blockSum > bestBlock) {
            bestBlock = blockSum;
        }
        i++;
    }

    return bestBlock;
}
