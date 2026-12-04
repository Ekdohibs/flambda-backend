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

(* The proofs of FlambdaReaperUnboxingRefinesWithin14Spec.v. Nothing here
   needs review.

   The rules read the position of an argument or a parameter only in
   [alias_parameter_usage] and [alias_argument_source], where an argument
   and a parameter with the same position are matched; every other rule
   on arguments and parameters holds for every position. So a solution
   closed under the rules on the facts with their positions moved is
   closed under the rules on the facts, where the moves agree on the
   pairs that those two rules match ([closed_moved]); [local_reads_used]
   and the reach read no position. The closure of the tables pulled from
   the unit's under the moved facts is [read_closed] of
   FlambdaReaperUnboxingRefinesWithin9Proofs.v; the six statements follow
   as there. The examples are computed; for every renaming in
   [cc_leading_refines_example], by [no_renaming_within] of
   FlambdaReaperUnboxingRefinesWithin13CcProofs.v, whose premises are
   computed, and the refinement by [positions_flow3_refines_observably],
   whose premises are computed. *)

From Stdlib Require Import ZArith List Bool PeanoNat.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsSpec
  FlambdaReaperCallingConventionsProofs FlambdaReaperNeverReturnsSpec
  FlambdaReaperUnboxingRefinesWithin2Proofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin13CcProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W2P.
  Import FlambdaReaperUnboxingRefinesWithin2Proofs.
  Abbreviation tables_flow3_refines_cc :=
    tables_flow3_refines_cc (only parsing).
  Abbreviation tables_never_refines_cc :=
    tables_never_refines_cc (only parsing).
End W2P.
Module W9P.
  Import FlambdaReaperUnboxingRefinesWithin9Proofs.
  Abbreviation read_closed := read_closed (only parsing).
  Abbreviation read_used_reach_covered :=
    read_used_reach_covered (only parsing).
End W9P.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation inb_In := inb_In (only parsing).
End W3P.
Module CCP.
  Import FlambdaReaperUnboxingRefinesWithin13CcProofs.
  Abbreviation no_renaming_within := no_renaming_within (only parsing).
  Abbreviation renamed_variable_of := renamed_variable_of (only parsing).
End CCP.
Module UE.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation interface := interface (only parsing).
  Abbreviation no_local := no_local (only parsing).
End UE.

(* ======================================================================== *)
(* The positions                                                            *)
(* ======================================================================== *)

Lemma moved_argument (pm : position_map) (F1 : facts) (f w : node)
    (i : nat) :
  g_argument (graph_of_facts F1) f i w ->
  g_argument (graph_of_facts (move_positions pm F1)) f (moved pm w i) w.
Proof.
  intros H. cbn [graph_of_facts g_argument move_positions f_argument].
  apply in_map_iff. exists (f, i, w). split; [ reflexivity | exact H ].
Qed.

Lemma moved_parameter (pm : position_map) (F1 : facts) (b t : node)
    (i : nat) :
  g_parameter (graph_of_facts F1) b i t ->
  g_parameter (graph_of_facts (move_positions pm F1)) b (moved pm b i) t.
Proof.
  intros H. cbn [graph_of_facts g_parameter move_positions f_parameter].
  apply in_map_iff. exists (b, i, t). split; [ reflexivity | exact H ].
Qed.

Lemma moved_positions_spec (pm : position_map) (F1 : facts) (S : solution)
    (f w b t : node) (i : nat) :
  moved_positions_ok pm F1 S = true ->
  g_argument (graph_of_facts F1) f i w ->
  g_parameter (graph_of_facts F1) b i t ->
  (s_usages S b w = true ∧ s_any_usage S b = false)
  ∨ (s_sources S w b = true ∧ s_any_source S w = false) ->
  moved pm b i = moved pm w i.
Proof.
  intros Hp Ha Hb Hr. cbn [graph_of_facts g_argument g_parameter] in Ha, Hb.
  unfold moved_positions_ok in Hp. rewrite forallb_forall in Hp.
  specialize (Hp _ Ha). cbv beta iota in Hp. rewrite forallb_forall in Hp.
  specialize (Hp _ Hb). cbv beta iota in Hp.
  rewrite Nat.eqb_refl in Hp. apply Nat.eqb_eq.
  destruct Hr as [[H1 H2] | [H1 H2]]; rewrite H1, H2 in Hp;
    cbn [negb andb orb] in Hp; [ exact Hp | ].
  rewrite orb_true_r in Hp. exact Hp.
Qed.

(* A solution closed under the rules on the moved facts is closed under
   the rules on the facts. *)
Lemma closed_moved (is_local : field -> bool) (pm : position_map)
    (F1 : facts) (S : solution) :
  moved_positions_ok pm F1 S = true ->
  closed is_local (graph_of_facts (move_positions pm F1)) S ->
  closed is_local (graph_of_facts F1) S.
Proof.
  intros Hp H.
  pose proof (alias_parameter_usage _ _ _ H) as Hpu.
  pose proof (alias_argument_source _ _ _ H) as Has.
  destruct H.
  constructor; intros.
  all: try solve
    [ match goal with
      | Hf : _ |- _ =>
        solve
          [ eapply Hf;
            first
              [ eassumption
              | eapply moved_argument; eassumption
              | eapply moved_parameter; eassumption
              | reflexivity ] ]
      end ].
  - (* alias_parameter_usage *)
    match goal with
    | Hpar : g_parameter _ ?base ?i ?to_, Hu : s_usages _ ?base ?bu = true,
      Hn : s_any_usage _ ?base = false,
      Harg : g_argument _ ?from ?i ?bu |- _ =>
      apply (Hpu base bu (moved pm base i) to_ from);
        [ exact (moved_parameter pm F1 base to_ i Hpar) | exact Hu | exact Hn
        | ]
    end.
    match goal with
    | Hpar : g_parameter _ ?base ?i ?to_, Hu : s_usages _ ?base ?bu = true,
      Hn : s_any_usage _ ?base = false,
      Harg : g_argument _ ?from ?i ?bu |- _ =>
      rewrite (moved_positions_spec pm F1 S from bu base to_ i Hp Harg Hpar
                 (or_introl (conj Hu Hn)));
      exact (moved_argument pm F1 from bu i Harg)
    end.
  - (* alias_argument_source *)
    match goal with
    | Harg : g_argument _ ?from ?i ?base,
      Hs : s_sources _ ?base ?bs = true,
      Hn : s_any_source _ ?base = false,
      Hpar : g_parameter _ ?bs ?i ?to_ |- _ =>
      apply (Has base bs (moved pm base i) to_ from);
        [ exact (moved_argument pm F1 from base i Harg) | exact Hs
        | exact Hn | ];
      rewrite <- (moved_positions_spec pm F1 S from base bs to_ i Hp Harg
                    Hpar (or_intror (conj Hs Hn)));
      exact (moved_parameter pm F1 bs to_ i Hpar)
    end.
Qed.

Lemma move_positions_nil (F : facts) : move_positions [] F = F.
Proof.
  destruct F as [al us ac co args params pr ai au as_ asu za].
  unfold move_positions. cbn [f_alias f_use f_accessor f_constructor
    f_argument f_parameter f_propagate f_alias_if_any_source f_any_usage
    f_any_source f_any_source_if_used f_zero_alloc_source].
  assert (Ha : map (fun '(a, i, w) => (a, moved [] w i, w)) args = args).
  { induction args as [ | [[a i] w] l IH ]; [ reflexivity | ].
    cbn [map]. rewrite IH. reflexivity. }
  assert (Hb : map (fun '(b, i, t) => (b, moved [] b i, t)) params = params).
  { induction params as [ | [[b i] t] l IH ]; [ reflexivity | ].
    cbn [map]. rewrite IH. reflexivity. }
  rewrite Ha, Hb. reflexivity.
Qed.

Lemma moved_positions_nil (F1 : facts) (S : solution) :
  moved_positions_ok [] F1 S = true.
Proof.
  unfold moved_positions_ok. apply forallb_forall.
  intros [[f i] w] _. apply forallb_forall. intros [[b i'] t] _.
  cbn [moved find]. rewrite Nat.eqb_refl, orb_true_r. reflexivity.
Qed.

Theorem positions_identity : positions_identity_statement.
Proof.
  intros is_local r F1 F T. unfold analysis_within_pos.
  rewrite move_positions_nil, moved_positions_nil, andb_true_r.
  reflexivity.
Qed.

(* ======================================================================== *)
(* The tables of the first rebuilt unit                                     *)
(* ======================================================================== *)

Theorem positions_closed : positions_closed_statement.
Proof.
  intros is_local r pm F1 F T Hw Hc Hl.
  unfold analysis_within_pos in Hw. apply andb_true_iff in Hw as [Hw Hp].
  destruct (W9P.read_closed is_local r (move_positions pm F1) F T Hw Hc Hl)
    as [H1 H2].
  split.
  - exact (closed_moved is_local pm F1 _ Hp H1).
  - exact H2.
Qed.

Theorem positions_used_reach_covered :
  positions_used_reach_covered_statement.
Proof.
  intros is_local r pm F1 F T e Hok Hw.
  unfold analysis_within_pos in Hw. apply andb_true_iff in Hw as [Hw _].
  exact (W9P.read_used_reach_covered is_local r (move_positions pm F1) F T e
           Hok Hw).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem positions_flow3_refines_cc :
  positions_flow3_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r pm
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (positions_closed is_local r pm _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (W2P.tables_flow3_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc nr Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (positions_used_reach_covered is_local r pm _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem positions_flow3_observably_local :
  positions_flow3_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r pm
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (positions_flow3_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc nr r pm Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem positions_flow3_refines_observably :
  positions_flow3_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r pm
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (positions_flow3_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc nr r pm Hslots Hfrag Hany Hrk Hwf Hone
           Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

Theorem positions_never_refines_cc :
  positions_never_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r pm
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (positions_closed is_local r pm _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (W2P.tables_never_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (positions_used_reach_covered is_local r pm _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem positions_never_observably_local :
  positions_never_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r pm
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (positions_never_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc r pm Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem positions_never_refines_observably :
  positions_never_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r pm
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (positions_never_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc r pm Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Theorem cc_leading_positions_example :
  cc_leading_positions_example_statement.
Proof.
  unfold cc_leading_positions_example_statement.
  repeat match goal with
         | |- _ ∧ _ => split; [ vm_compute; reflexivity | ]
         end.
  vm_compute; reflexivity.
Qed.

Theorem cc_leading_refines_example : cc_leading_refines_example_statement.
Proof.
  unfold cc_leading_refines_example_statement.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split.
  { intros r Hr.
    assert (E : facts_poison_ok (fun _ => false) CcLeadingRefines.facts
                  CcLeadingRefines.tables
                  (rename_facts r CcLeadingRefines.facts1)
                = false).
    { apply (CCP.no_renaming_within CcLeadingRefines.facts
               CcLeadingRefines.facts1 CcLeadingRefines.tables r
               (Node_variable 60%positive) (Node_variable 42%positive)
               (Node_made 6%positive) (Node_made 7%positive)
               (Node_made 8%positive)).
      - apply (CCP.renamed_variable_of r CcLeadingRefines.unit_expr);
          [ exact Hr | ].
        vm_compute. reflexivity.
      - apply (CCP.renamed_variable_of r CcLeadingRefines.unit_expr);
          [ exact Hr | ].
        vm_compute. reflexivity.
      - apply (W3P.inb_In node_field_node_eq_dec). vm_compute. reflexivity.
      - apply (W3P.inb_In node_nat_node_eq_dec). vm_compute. reflexivity.
      - apply (W3P.inb_In node_pair_eq_dec). vm_compute. reflexivity.
      - vm_compute. reflexivity.
      - vm_compute. reflexivity.
      - vm_compute. reflexivity.
      - vm_compute. reflexivity. }
    unfold analysis_within_read. rewrite E, andb_false_r. reflexivity. }
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  (* The facts and the code deps as the statement has them. *)
  assert (Hf : CcLeadingRefines.facts
               = traverse_unit Auto UE.interface CcLeadingRefines.unit_expr)
    by reflexivity.
  assert (Hc : CcLeadingRefines.code_deps
               = unit_code_deps Auto UE.interface CcLeadingRefines.unit_expr)
    by reflexivity.
  rewrite Hf, Hc.
  apply (positions_flow3_refines_observably Auto UE.no_local UE.interface
           CcLeadingRefines.unit_expr CcLeadingRefines.tables
           CcLeadingRefines.cannot_change [] [] true (fun _ => false)
           CcLeadingRefines.r CcLeadingRefines.pm);
    [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
    | vm_compute; reflexivity .. ].
Qed.
