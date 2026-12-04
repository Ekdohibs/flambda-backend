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

(* The proofs of FlambdaReaperClosuresTablesSlotsScheduleSpec.v: those of
   FlambdaReaperClosuresTablesSlotsProofs.v, from those of
   FlambdaReaperClosuresTablesFieldsScheduleProofs.v. Nothing here needs
   review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperLeastSpec FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesClosuresSpec FlambdaReaperClosuresTablesSpec
  FlambdaReaperClosuresTablesFieldsSpec FlambdaReaperClosuresTablesSlotsSpec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperTypesProofs
  FlambdaReaperTypesTraversalProofs FlambdaReaperClosuresExactProofs
  FlambdaReaperRebuildProofs FlambdaReaperClosuresTablesProofs
  FlambdaReaperClosuresTablesFieldsProofs.
From OxCamlFlambda2 Require Import FlambdaReaperSolutionProofs.
From OxCamlFlambda2 Require Import FlambdaReaperClosuresTablesSlotsProofs
  FlambdaReaperScheduleSpec FlambdaReaperClosuresTablesSlotsScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperClosuresTablesFieldsScheduleProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module SFT.
  Import FlambdaReaperClosuresTablesFieldsScheduleProofs.
  Abbreviation sched_field_origin := sched_field_origin (only parsing).
  Abbreviation schedule_repr_frag2_refines_cc :=
    schedule_repr_frag2_refines_cc (only parsing).
  Abbreviation schedule_repr_frag2_observably :=
    schedule_repr_frag2_observably (only parsing).
  Abbreviation schedule_repr_frag2_local :=
    schedule_repr_frag2_local (only parsing).
End SFT.

Theorem schedule_changed_field_in_set : schedule_changed_field_in_set_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr x slot decls vs r w uf Hflow Hwfu Honce Hsched Htables Hx
    Hlk Hfu.
  destruct (SFT.sched_field_origin is_local u e T cannot_change max_unbox_size
              lambda_lifting dominated to_unbox tcr x slot decls vs r Hflow
              Hwfu Hsched Htables Hx Hlk _ uf Hfu)
    as (x0 & w' & _ & from & Ew & _ & _ & Hfrom & g & Hx0x).
  injection Ew as <-.
  destruct (TTP.function_slots_mutual_traversal u e Hflow Hwfu Honce x0
              (Node_variable x) g Hx0x)
    as (g0 & Hxx0).
  destruct (let_node_exact u e x slot decls vs Hflow Hwfu Honce Hx)
    as (_ & _ & E3 & _).
  pose proof (proj1 (proj2 (E3 g0 x0 Hxx0) w from) Hfrom) as Hxw.
  destruct (closure_value_slots Auto u e x slot decls vs w from Hflow Honce
              Hx Hxw)
    as (a & Ha & _).
  rewrite Ha. discriminate.
Qed.

Theorem schedule_repr_unboxing_frag3_sound :
  schedule_repr_unboxing_frag3_sound_statement.
Proof.
  intros nr is_local u e T cannot_change max_unbox_size lambda_lifting
    code_deps dominated to_unbox tcr Hflow Hwfu Honce Hsched Htables H.
  unfold repr_unboxing_frag3_nr in H. unfold repr_unboxing_frag2_nr.
  apply andb_true_iff in H as [H Huses]. rewrite Huses, andb_true_r.
  refine (proj1 (with_mono _ _ _ _ _ _ _ _ _ _ (let_bindings e) _ _ _) e []
            [] (fun p Hp => Hp) H).
  intros x kind d body r Hx Hch Hfrag.
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c | mf mt c];
    cbn [changed_set_frag3_ok] in Hfrag; try discriminate Hfrag.
  unfold changed_name, changed_of_node in Hch.
  cbn [changed_set_frag2_ok].
  apply andb_true_iff in Hfrag as [Hfrag Hfields].
  rewrite Hfrag. cbn [andb].
  rewrite forallb_forall in Hfields |- *. intros [f uf] Hfu.
  specialize (Hfields _ Hfu).
  destruct f as [i k | w | fs | | | | cw | rc | ]; try reflexivity.
  cbn [repr_field_frag3_ok] in Hfields.
  destruct (lookup w vs) as [a | ] eqn:Hw; [ exact Hfields | ].
  exfalso.
  exact (schedule_changed_field_in_set
           is_local u e T cannot_change max_unbox_size
           lambda_lifting dominated to_unbox tcr x slot decls vs r w uf Hflow
           Hwfu Honce Hsched Htables Hx Hch Hfu Hw).
Qed.

(* ======================================================================== *)
(* The refinement                                                           *)
(* ======================================================================== *)

Theorem schedule_repr_frag3_refines_cc :
  schedule_repr_frag3_refines_cc_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr pdc nr Hloc Hflow Hwfu Honce Hsched Hcc Htables Hfrag Hreads.
  exact (SFT.schedule_repr_frag2_refines_cc is_local u e T cannot_change
           max_unbox_size lambda_lifting dominated to_unbox tcr pdc nr Hloc
           Hflow Hwfu Honce Hsched Hcc Htables
           (schedule_repr_unboxing_frag3_sound nr is_local u e T cannot_change
              max_unbox_size lambda_lifting _ dominated to_unbox tcr Hflow
              Hwfu Honce Hsched Htables Hfrag)
           Hreads).
Qed.

Theorem schedule_repr_frag3_observably :
  schedule_repr_frag3_observably_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr pdc nr Hloc Hproj Hflow Hany Hres Hwfu Honce Hexits Hsched
    Hcc Hexact Hccc Hwidgets Htables Hfrag Hreads.
  exact (SFT.schedule_repr_frag2_observably is_local u e T cannot_change
           max_unbox_size lambda_lifting dominated to_unbox tcr pdc nr Hloc
           Hproj Hflow Hany Hres Hwfu Honce Hexits Hsched Hcc Hexact Hccc
           Hwidgets Htables
           (schedule_repr_unboxing_frag3_sound nr is_local u e T cannot_change
              max_unbox_size lambda_lifting _ dominated to_unbox tcr Hflow
              Hwfu Honce Hsched Htables Hfrag)
           Hreads).
Qed.

Theorem schedule_repr_frag3_local : schedule_repr_frag3_local_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr pdc nr Hloc Hflow Hany Hres Hwfu Honce Hexits Hsched Hcc
    Hlocal Hexact Hccc Hwidgets Htables Hfrag Hreads.
  exact (SFT.schedule_repr_frag2_local is_local u e T cannot_change
           max_unbox_size lambda_lifting dominated to_unbox tcr pdc nr Hloc
           Hflow Hany Hres Hwfu Honce Hexits Hsched Hcc Hlocal Hexact Hccc
           Hwidgets Htables
           (schedule_repr_unboxing_frag3_sound nr is_local u e T cannot_change
              max_unbox_size lambda_lifting _ dominated to_unbox tcr Hflow
              Hwfu Honce Hsched Htables Hfrag)
           Hreads).
Qed.
