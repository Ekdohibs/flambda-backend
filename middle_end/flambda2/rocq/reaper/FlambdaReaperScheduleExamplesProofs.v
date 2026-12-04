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

(* The proofs of FlambdaReaperScheduleExamplesSpec.v. Nothing here needs
   review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperFlowSpec FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperLeast
  FlambdaReaperNoLeastSpec FlambdaReaperScheduleSpec
  FlambdaReaperScheduleExamplesSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperScheduleProofs.
Import ListNotations.

Module X.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation no_local := no_local (only parsing).
  Abbreviation interface := interface (only parsing).
End X.

Module S.
  Import FlambdaReaperScheduleProofs.
  Abbreviation inflate_schedule := inflate_schedule (only parsing).
  Abbreviation schedule_rebuild_refines_observably :=
    schedule_rebuild_refines_observably (only parsing).
  Abbreviation schedule_rebuild_cc_auto_refines_observably :=
    schedule_rebuild_cc_auto_refines_observably (only parsing).
End S.

(* The premises of the statements of the rebuild that the unit [e]
   meets, as one test. *)
Definition example_ok (e : expr) : bool :=
  in_flow_fragment e && any_kind_arguments e && results_kinded [] [] e
  && well_formed_unit X.interface e && exits_one_value X.interface e.

Lemma example_ok_spec (e : expr) :
  example_ok e = true ->
  in_flow_fragment e = true ∧ any_kind_arguments e = true
  ∧ results_kinded [] [] e = true ∧ well_formed_unit X.interface e = true
  ∧ exits_one_value X.interface e = true.
Proof.
  unfold example_ok. intros H.
  apply andb_true_iff in H as [H H5]. apply andb_true_iff in H as [H H4].
  apply andb_true_iff in H as [H H3]. apply andb_true_iff in H as [H1 H2].
  auto 6.
Qed.

Lemma examples_ok : forallb example_ok ScheduleExamples.units = true.
Proof. vm_compute. reflexivity. Qed.

Lemma example_ok_of (e : expr) :
  e ∈ ScheduleExamples.units -> example_ok e = true.
Proof.
  intros He. pose proof examples_ok as H.
  rewrite forallb_forall in H. exact (H e He).
Qed.

(* The tables of [inflate] on each unit are closed. *)
Lemma examples_closed :
  forallb
    (fun e =>
       check_closed X.no_local (traverse_unit Auto X.interface e)
         (inflate X.no_local (traverse_unit Auto X.interface e) 200
            empty_tables))
    ScheduleExamples.units
  = true.
Proof. vm_compute. reflexivity. Qed.

Theorem schedule_examples : schedule_examples_statement.
Proof.
  intros e He.
  pose proof examples_closed as H. rewrite forallb_forall in H.
  exact (S.inflate_schedule _ _ _ (H e He)).
Qed.

Lemma no_local_slots : is_local_slots_only X.no_local.
Proof. intros f H. discriminate H. Qed.

Theorem schedule_examples_refine : schedule_examples_refine_statement.
Proof.
  intros e preserve_direct_calls He. cbv zeta.
  destruct (example_ok_spec e (example_ok_of e He))
    as (Hfrag & Hargs & Hkinded & Hwf & Hexits).
  pose proof (schedule_examples e He) as Hsched.
  split.
  - exact (S.schedule_rebuild_refines_observably Auto X.no_local
             X.interface e _ preserve_direct_calls no_local_slots
             (or_introl (fun _ => eq_refl)) Hfrag Hargs Hkinded Hwf Hexits
             Hsched).
  - exact (S.schedule_rebuild_cc_auto_refines_observably X.no_local
             X.interface e _ preserve_direct_calls no_local_slots
             (or_introl (fun _ => eq_refl)) Hfrag Hargs Hkinded Hwf Hexits
             Hsched).
Qed.
