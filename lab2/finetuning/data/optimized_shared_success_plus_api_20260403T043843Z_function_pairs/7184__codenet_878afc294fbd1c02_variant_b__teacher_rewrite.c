/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7184
 * Dataset record id: teacher::codenet_878afc294fbd1c02_variant_b::whitelist_strict_v1
 * sample_id: codenet_878afc294fbd1c02_variant_b
 * split: val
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
int maximizeFilledCellsByNeighborhood(const int *capacity, int *rocks, int rows, int cols, int additionalRocks) {
    if (capacity == 0 || rocks == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (additionalRocks < 0) {
        additionalRocks = 0;
    }

    int filled = 0;
    int total = rows * cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (rocks[idx] >= capacity[idx]) {
                rocks[idx] = capacity[idx];
                ++filled;
            }
        }
    }

    for (int step = 0; step < total; ++step) {
        int bestIdx = -1;
        int bestNeed = 0;
        int bestNeighborScore = -1;

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                if (rocks[idx] >= capacity[idx]) {
                    continue;
                }

                int need = capacity[idx] - rocks[idx];
                if (need > additionalRocks) {
                    continue;
                }

                int neighborScore = 0;
                if (r > 0) {
                    int n = (r - 1) * cols + c;
                    neighborScore += (rocks[n] >= capacity[n]);
                }
                if (r + 1 < rows) {
                    int n = (r + 1) * cols + c;
                    neighborScore += (rocks[n] >= capacity[n]);
                }
                if (c > 0) {
                    int n = r * cols + (c - 1);
                    neighborScore += (rocks[n] >= capacity[n]);
                }
                if (c + 1 < cols) {
                    int n = r * cols + (c + 1);
                    neighborScore += (rocks[n] >= capacity[n]);
                }

                if (bestIdx < 0 ||
                    neighborScore > bestNeighborScore ||
                    (neighborScore == bestNeighborScore && need < bestNeed) ||
                    (neighborScore == bestNeighborScore && need == bestNeed && idx < bestIdx)) {
                    bestIdx = idx;
                    bestNeed = need;
                    bestNeighborScore = neighborScore;
                }
            }
        }

        if (bestIdx < 0) {
            break;
        }

        rocks[bestIdx] += bestNeed;
        additionalRocks -= bestNeed;
        ++filled;
    }

    return filled;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maximizeFilledCellsByNeighborhood(const int *capacity, int *rocks, int rows, int cols, int additionalRocks)
{
    if (capacity == 0 || rocks == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (additionalRocks < 0) {
        additionalRocks = 0;
    }

    int filled = 0;
    int total = rows * cols;

    {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(total - i));
            vint32m4_t vro = __riscv_vle32_v_i32m4((const int32_t *)(rocks + i), vl);
            vint32m4_t vcap = __riscv_vle32_v_i32m4((const int32_t *)(capacity + i), vl);
            vbool8_t mfull = __riscv_vmsge_vv_i32m4_b8(vro, vcap, vl);
            filled += (int)__riscv_vcpop_m_b8(mfull, vl);
            __riscv_vse32_v_i32m4_m(mfull, (int32_t *)(rocks + i), vcap, vl);
            i += (int)vl;
        }
    }

    int up[cols];
    int cur[cols];
    int down[cols];
    int neighborRow[cols];

    for (int step = 0; step < total; ++step) {
        int bestIdx = -1;
        int bestNeed = 0;
        int bestNeighborScore = -1;

        for (int c = 0; c < cols; ++c) {
            up[c] = 0;
        }

        {
            int base0 = 0;
            for (int c = 0; c < cols; ++c) {
                int idx = base0 + c;
                cur[c] = (rocks[idx] >= capacity[idx]) ? 1 : 0;
            }
        }

        if (rows > 1) {
            int base1 = cols;
            for (int c = 0; c < cols; ++c) {
                int idx = base1 + c;
                down[c] = (rocks[idx] >= capacity[idx]) ? 1 : 0;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                down[c] = 0;
            }
        }

        for (int r = 0; r < rows; ++r) {
            int rowBase = r * cols;

            if (cols == 1) {
                neighborRow[0] = 0;
            } else {
                neighborRow[0] = cur[1];
                for (int c = 1; c < cols - 1; ++c) {
                    neighborRow[c] = cur[c - 1] + cur[c + 1];
                }
                neighborRow[cols - 1] = cur[cols - 2];
            }

            int cvec = 0;
            while (cvec < cols) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - cvec));
                vint32m1_t vscore = __riscv_vle32_v_i32m1(neighborRow + cvec, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(up + cvec, vl);
                vint32m1_t vdown = __riscv_vle32_v_i32m1(down + cvec, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, vup, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, vdown, vl);
                __riscv_vse32_v_i32m1(neighborRow + cvec, vscore, vl);
                cvec += (int)vl;
            }

            for (int c = 0; c < cols; ++c) {
                int idx = rowBase + c;
                if (cur[c]) {
                    continue;
                }

                int need = capacity[idx] - rocks[idx];
                if (need > additionalRocks) {
                    continue;
                }

                int neighborScore = neighborRow[c];
                if (bestIdx < 0 ||
                    neighborScore > bestNeighborScore ||
                    (neighborScore == bestNeighborScore && need < bestNeed) ||
                    (neighborScore == bestNeighborScore && need == bestNeed && idx < bestIdx)) {
                    bestIdx = idx;
                    bestNeed = need;
                    bestNeighborScore = neighborScore;
                }
            }

            if (r + 1 < rows) {
                for (int c = 0; c < cols; ++c) {
                    up[c] = cur[c];
                    cur[c] = down[c];
                }

                if (r + 2 < rows) {
                    int nextBase = (r + 2) * cols;
                    for (int c = 0; c < cols; ++c) {
                        int idx = nextBase + c;
                        down[c] = (rocks[idx] >= capacity[idx]) ? 1 : 0;
                    }
                } else {
                    for (int c = 0; c < cols; ++c) {
                        down[c] = 0;
                    }
                }
            }
        }

        if (bestIdx < 0) {
            break;
        }

        rocks[bestIdx] += bestNeed;
        additionalRocks -= bestNeed;
        ++filled;
    }

    return filled;
}
