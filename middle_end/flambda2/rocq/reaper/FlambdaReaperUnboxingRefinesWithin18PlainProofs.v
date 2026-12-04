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

(* The proofs of FlambdaReaperUnboxingRefinesWithin18PlainSpec.v. Nothing
   here needs review: the analysis of the first rebuilt unit within the
   unit's is FlambdaReaperUnboxingRefinesWithin18ValuedProofs.v, the
   premise [returns_unused_ok] is
   FlambdaReaperUnboxingRefinesWithin18ReturnsProofs
  FlambdaReaperNoLeastProofs FlambdaReaperScheduleProofs.v, and the
   statements of the class follow from those of
   FlambdaReaperUnboxingRefinesWithin9Proofs.v as in
   FlambdaReaperUnboxingRefinesWithin10Proofs.v, the tables of the
   schedule being closed. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaWellKindedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin11Spec FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesWithin18PlainSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin18ValuedProofs
  FlambdaReaperUnboxingRefinesWithin18ReturnsProofs
  FlambdaReaperUnboxingRefinesWithin11Proofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W9P.
  Import FlambdaReaperUnboxingRefinesWithin9Proofs.
  Abbreviation read_flow3_refines_cc := read_flow3_refines_cc (only parsing).
  Abbreviation read_flow3_observably_local :=
    read_flow3_observably_local (only parsing).
  Abbreviation read_flow3_refines_observably :=
    read_flow3_refines_observably (only parsing).
  Abbreviation read_never_refines_cc := read_never_refines_cc (only parsing).
  Abbreviation read_never_observably_local :=
    read_never_observably_local (only parsing).
  Abbreviation read_never_refines_observably :=
    read_never_refines_observably (only parsing).
End W9P.
Module W18V.
  Import FlambdaReaperUnboxingRefinesWithin18ValuedProofs.
  Abbreviation sched_plain_read_valued_gen :=
    sched_plain_read_valued_gen (only parsing).
End W18V.
Module W11G.
  Import FlambdaReaperUnboxingRefinesWithin11Proofs.
  Abbreviation dead := dead (only parsing).
  Abbreviation dead_set_dead := dead_set_dead (only parsing).
  Abbreviation rr_parts := rr_parts (only parsing).
End W11G.
Module W18T.
  Import FlambdaReaperUnboxingRefinesWithin18ReturnsProofs.
  Abbreviation sched_returns_unused_of_set :=
    sched_returns_unused_of_set (only parsing).
  Abbreviation sched_plain_returns_unused_gen :=
    sched_plain_returns_unused_gen (only parsing).
End W18T.

(* ======================================================================== *)
(* The analysis of the first rebuilt unit                                   *)
(* ======================================================================== *)

Theorem sched_plain_read_valued : sched_plain_read_valued_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HS Hvu Hret.
  exact (W18V.sched_plain_read_valued_gen flag u e T cannot_change pdc Hpu
           Hcc Hpr Hco HS Hvu Hret).
Qed.

Theorem sched_returns_unused_of_reads :
  sched_returns_unused_of_reads_statement.
Proof.
  intros F T HS Hiso Hrr.
  exact (W18T.sched_returns_unused_of_set F T (W11G.dead F T) HS Hiso
           (W11G.dead_set_dead F T) (W11G.rr_parts F T Hrr)).
Qed.

Theorem sched_plain_read_reads : sched_plain_read_reads_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hkept HS Hvu Hiso Hrr.
  exact (W18V.sched_plain_read_valued_gen flag u e T cannot_change pdc Hpu
           Hcc Hpr Hkept HS Hvu
           (sched_returns_unused_of_reads _ T HS Hiso Hrr)).
Qed.

Theorem sched_plain_returns_unused : sched_plain_returns_unused_statement.
Proof.
  intros flag u e T pdc Hpu Hpr HS Hvu.
  exact (W18T.sched_plain_returns_unused_gen flag u e T pdc Hpu Hpr HS Hvu).
Qed.

Theorem sched_plain_read_valued_least :
  sched_plain_read_valued_least_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hkept HS Hvu.
  exact (W18V.sched_plain_read_valued_gen flag u e T cannot_change pdc Hpu
           Hcc Hpr Hkept HS Hvu
           (W18T.sched_plain_returns_unused_gen flag u e T pdc Hpu Hpr HS
              Hvu)).
Qed.

(* ======================================================================== *)
(* The statements of the class                                              *)
(* ======================================================================== *)

Ltac finish_s :=
  first
    [ assumption
    | exact W5P.no_local_slots
    | left; intros; reflexivity
    | match goal with
      | H : schedule_solution _ _ _ |- check_closed _ _ _ = true =>
        exact (proj2 H)
      end ].

(* The analysis of the first rebuilt unit within the unit's, with
   [returns_unused_ok] derived. *)
Ltac sched_valued flag u e T cannot_change pdc :=
  let Hret := fresh "Hret" in
  assert (Hret : returns_unused_ok (traverse_unit flag u e) T = true)
    by (apply (W18T.sched_plain_returns_unused_gen flag u e T pdc);
        assumption);
  destruct (W18V.sched_plain_read_valued_gen flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.

Theorem sched_plain_flow3_refines_cc :
  sched_plain_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  sched_valued flag u e T cannot_change pdc.
  apply (W9P.read_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_plain_flow3_observably_local :
  sched_plain_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  sched_valued flag u e T cannot_change pdc.
  apply (W9P.read_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_plain_flow3_refines_observably :
  sched_plain_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  sched_valued flag u e T cannot_change pdc.
  apply (W9P.read_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_plain_never_refines_cc :
  sched_plain_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  sched_valued flag u e T cannot_change pdc.
  apply (W9P.read_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_plain_never_observably_local :
  sched_plain_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  sched_valued flag u e T cannot_change pdc.
  apply (W9P.read_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_plain_never_refines_observably :
  sched_plain_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  sched_valued flag u e T cannot_change pdc.
  apply (W9P.read_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.
