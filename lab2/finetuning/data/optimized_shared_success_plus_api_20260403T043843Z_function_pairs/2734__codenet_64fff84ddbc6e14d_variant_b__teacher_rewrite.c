/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2734
 * Dataset record id: teacher::codenet_64fff84ddbc6e14d_variant_b::grounded_direct_v1
 * sample_id: codenet_64fff84ddbc6e14d_variant_b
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
int accumulate_ordered_bigram_blocks(const char **words, int wordsSize, const char *order, int heatmap[26][26]) {
    const int letters = 26;
    int charorder[26];
    int inconsistencies = 0;

    if (heatmap == 0) {
        return -1;
    }

    for (int r = 0; r < letters; r++) {
        for (int c = 0; c < letters; c++) {
            heatmap[r][c] = 0;
        }
    }

    if (words == 0 || order == 0 || wordsSize < 0) {
        return -1;
    }

    for (int i = 0; i < letters; i++) {
        charorder[i] = -1;
    }

    for (int i = 0; i < letters; i++) {
        char ch = order[i];
        if (ch == '\0' || ch < 'a' || ch > 'z') {
            return -1;
        }
        if (charorder[ch - 'a'] != -1) {
            return -1;
        }
        charorder[ch - 'a'] = i;
    }

    if (wordsSize < 2) {
        return 0;
    }

    for (int i = 0; i < wordsSize - 1; i++) {
        const char *left = words[i];
        const char *right = words[i + 1];

        if (left == 0 || right == 0) {
            inconsistencies++;
            continue;
        }

        int j = 0;
        while (left[j] != '\0' && right[j] != '\0' && left[j] == right[j]) {
            int idx = left[j] - 'a';
            if (idx >= 0 && idx < letters && charorder[idx] >= 0) {
                int p = charorder[idx];
                heatmap[p][p] += 1;
            } else {
                inconsistencies++;
            }
            j++;
        }

        if (left[j] == '\0' && right[j] == '\0') {
            continue;
        }
        if (left[j] != '\0' && right[j] == '\0') {
            inconsistencies++;
            continue;
        }
        if (left[j] == '\0' && right[j] != '\0') {
            continue;
        }

        int li = left[j] - 'a';
        int ri = right[j] - 'a';
        if (li < 0 || li >= letters || ri < 0 || ri >= letters) {
            inconsistencies++;
            continue;
        }

        int u = charorder[li];
        int v = charorder[ri];
        if (u < 0 || v < 0) {
            inconsistencies++;
            continue;
        }

        heatmap[u][v] += 4;

        for (int dr = -1; dr <= 1; dr++) {
            int rr = u + dr;
            if (rr < 0 || rr >= letters) {
                continue;
            }
            for (int dc = -1; dc <= 1; dc++) {
                int cc = v + dc;
                if (cc < 0 || cc >= letters) {
                    continue;
                }
                if (dr == 0 && dc == 0) {
                    continue;
                }
                heatmap[rr][cc] += 1;
            }
        }
    }

    for (int br = 0; br < letters; br += 2) {
        for (int bc = 0; bc < letters; bc += 2) {
            int block_sum = 0;
            for (int r = br; r < br + 2 && r < letters; r++) {
                for (int c = bc; c < bc + 2 && c < letters; c++) {
                    block_sum += heatmap[r][c];
                }
            }
            if (block_sum == 0) {
                continue;
            }
            int bonus = block_sum / 4;
            for (int r = br; r < br + 2 && r < letters; r++) {
                for (int c = bc; c < bc + 2 && c < letters; c++) {
                    heatmap[r][c] += bonus;
                }
            }
        }
    }

    return inconsistencies;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_ordered_bigram_blocks(const char **words, int wordsSize, const char *order, int heatmap[26][26])
{
    const int letters = 26;
    int charorder[26];
    int inconsistencies = 0;

    if (heatmap == 0) {
        return -1;
    }

    {
        int32_t *hm = (int32_t *)&heatmap[0][0];
        size_t remaining = (size_t)(letters * letters);
        size_t offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(hm + offset, vz, vl);
            offset += vl;
            remaining -= vl;
        }
    }

    if (words == 0 || order == 0 || wordsSize < 0) {
        return -1;
    }

    {
        size_t remaining = (size_t)letters;
        size_t offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m4(remaining);
            vint32m4_t vm1 = __riscv_vmv_v_x_i32m4(-1, vl);
            __riscv_vse32_v_i32m4((int32_t *)charorder + offset, vm1, vl);
            offset += vl;
            remaining -= vl;
        }
    }

    for (int i = 0; i < letters; i++) {
        char ch = order[i];
        if (ch == '\0' || ch < 'a' || ch > 'z') {
            return -1;
        }
        if (charorder[ch - 'a'] != -1) {
            return -1;
        }
        charorder[ch - 'a'] = i;
    }

    if (wordsSize < 2) {
        return 0;
    }

    for (int i = 0; i < wordsSize - 1; i++) {
        const char *left = words[i];
        const char *right = words[i + 1];

        if (left == 0 || right == 0) {
            inconsistencies++;
            continue;
        }

        int j = 0;
        while (left[j] != '\0' && right[j] != '\0' && left[j] == right[j]) {
            int idx = left[j] - 'a';
            if (idx >= 0 && idx < letters && charorder[idx] >= 0) {
                int p = charorder[idx];
                heatmap[p][p] += 1;
            } else {
                inconsistencies++;
            }
            j++;
        }

        if (left[j] == '\0' && right[j] == '\0') {
            continue;
        }
        if (left[j] != '\0' && right[j] == '\0') {
            inconsistencies++;
            continue;
        }
        if (left[j] == '\0' && right[j] != '\0') {
            continue;
        }

        int li = left[j] - 'a';
        int ri = right[j] - 'a';
        if (li < 0 || li >= letters || ri < 0 || ri >= letters) {
            inconsistencies++;
            continue;
        }

        int u = charorder[li];
        int v = charorder[ri];
        if (u < 0 || v < 0) {
            inconsistencies++;
            continue;
        }

        heatmap[u][v] += 4;

        for (int dr = -1; dr <= 1; dr++) {
            int rr = u + dr;
            if (rr < 0 || rr >= letters) {
                continue;
            }
            for (int dc = -1; dc <= 1; dc++) {
                int cc = v + dc;
                if (cc < 0 || cc >= letters) {
                    continue;
                }
                if (dr == 0 && dc == 0) {
                    continue;
                }
                heatmap[rr][cc] += 1;
            }
        }
    }

    for (int br = 0; br < letters; br += 2) {
        for (int bc = 0; bc < letters; bc += 2) {
            int block_sum = 0;
            for (int r = br; r < br + 2 && r < letters; r++) {
                for (int c = bc; c < bc + 2 && c < letters; c++) {
                    block_sum += heatmap[r][c];
                }
            }
            if (block_sum == 0) {
                continue;
            }

            int bonus = block_sum / 4;
            int width = letters - bc;
            if (width > 2) {
                width = 2;
            }

            for (int r = br; r < br + 2 && r < letters; r++) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)width);
                int32_t *row_ptr = (int32_t *)&heatmap[r][bc];
                vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr, vl);
                vint32m1_t vupd = __riscv_vadd_vx_i32m1(vrow, bonus, vl);
                __riscv_vse32_v_i32m1(row_ptr, vupd, vl);
            }
        }
    }

    return inconsistencies;
}
