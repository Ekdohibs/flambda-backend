(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)


(* The proofs of FlambdaReaperUnboxingRefinesWithin5Spec.v. Nothing here
   needs review.

   [plain_within], [plain_constructor_sites], [plain_analysis_within]: the
   relation of the two runs of the traversal
   (FlambdaReaperUnboxingRefinesWithin5SimProofs). [plain_unit_poison]:
   the facts of the unit
   (FlambdaReaperUnboxingRefinesWithin5PoisonProofs).
   [plain_analysis_within_constants]: the two. The six statements of
   FlambdaReaperUnboxingRefinesWithin3Spec.v: those statements, with the
   renaming of [plain_analysis_within]. [poison_field_example],
   [call_example], [unused_constants]: the facts, the least tables, the
   first rebuild and the checks are computed; for the last,
   [unit_poison_ok] is [false], and with it [analysis_within] for every
   renaming; so too for [auto_dead_call]. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperUnboxing
  FlambdaReaperLeastSpec FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin5SimProofs
  FlambdaReaperUnboxingRefinesWithin5PoisonProofs.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs.
From OxCamlFlambda2 Require Import FlambdaMapSpec FlambdaMapProofs.
Import ListNotations.

Theorem plain_within : plain_within_statement.
Proof.
  intros flag is_local u e T cannot_change pdc Hpu Hcc Hpr Hcl.
  exact (plain_within_sim flag is_local u e T cannot_change pdc Hpu Hcc Hpr
           Hcl).
Qed.

Theorem plain_constructor_sites : plain_constructor_sites_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr HL.
  exact (plain_constructor_sites_sim flag u e T cannot_change pdc Hpu Hcc Hpr
           HL).
Qed.

Theorem plain_analysis_within : plain_analysis_within_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL Hup.
  exact (plain_analysis_within_sim flag u e T cannot_change pdc Hpu Hcc Hpr
           Hco HL Hup).
Qed.

Theorem plain_unit_poison : plain_unit_poison_statement.
Proof.
  intros flag u e T pdc Hpu Hpr Hflag HL Hcu.
  exact (plain_unit_poison_sim flag u e T pdc Hpu Hpr Hflag HL Hcu).
Qed.

Theorem plain_analysis_within_constants :
  plain_analysis_within_constants_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco Hflag HL Hcu.
  exact (plain_analysis_within_sim flag u e T cannot_change pdc Hpu Hcc Hpr
           Hco HL (plain_unit_poison_sim flag u e T pdc Hpu Hpr Hflag HL Hcu)).
Qed.

Lemma no_local_slots : is_local_slots_only (fun _ => false).
Proof. intros f H. discriminate H. Qed.

Ltac finish_w3 :=
  first
    [ assumption
    | exact no_local_slots
    | left; intros; reflexivity
    | match goal with
      | H : least_solution _ _ _ |- check_closed _ _ _ = true =>
        exact (proj1 H)
      end ].

Theorem plain_flow3_refines_cc : plain_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_sim flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (analysis_within_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change
           dominated to_unbox pdc nr r); finish_w3.
Qed.

Theorem plain_flow3_observably_local : plain_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_sim flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (analysis_within_flow3_observably_local flag (fun _ => false) u e T
           cannot_change
           dominated to_unbox pdc nr r); finish_w3.
Qed.

Theorem plain_flow3_refines_observably :
  plain_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_sim flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (analysis_within_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change
           dominated to_unbox pdc nr r); finish_w3.
Qed.

Theorem plain_never_refines_cc : plain_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_sim flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (analysis_within_never_refines_cc flag (fun _ => false) u e T
           cannot_change
           dominated to_unbox pdc r); finish_w3.
Qed.

Theorem plain_never_observably_local : plain_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_sim flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (analysis_within_never_observably_local flag (fun _ => false) u e T
           cannot_change
           dominated to_unbox pdc r); finish_w3.
Qed.

Theorem plain_never_refines_observably :
  plain_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_sim flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (analysis_within_never_refines_observably flag (fun _ => false) u e T
           cannot_change
           dominated to_unbox pdc r); finish_w3.
Qed.

Theorem poison_field_example : poison_field_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    FieldExample.facts 40); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

Theorem call_example : call_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split.
  { intros id Hid. apply among_In in Hid. vm_compute in Hid.
    destruct Hid as [<- | []]. vm_compute. reflexivity. }
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    CallExample.facts 40); vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

Lemma constants_poison_rejected :
  unit_poison_ok (fun _ => false) ConstantsExample.facts ConstantsExample.tables
  = false.
Proof. vm_compute. reflexivity. Qed.

Theorem unused_constants : unused_constants_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    ConstantsExample.facts 40); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  intros r. unfold analysis_within. rewrite constants_poison_rejected.
  reflexivity.
Qed.

Lemma auto_poison_rejected :
  unit_poison_ok (fun _ => false) AutoExample.facts AutoExample.tables
  = false.
Proof. vm_compute. reflexivity. Qed.

Theorem auto_dead_call : auto_dead_call_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    AutoExample.facts 60); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ exact auto_poison_rejected | ].
  intros r. unfold analysis_within. rewrite auto_poison_rejected.
  reflexivity.
Qed.
