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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresReadSpec.v.

   The least tables below a closed one: [covered S a] is what the closed
   solution [S] has of a tuple [a] that the rules derive, an alias as
   [flows] (the uses of its target are those of its source, and the
   sources of its source those of its target, up to any usage and any
   source), a usage or a source up to any usage or any source with the
   flow between its nodes. Each rule keeps it ([derivable_covered], an
   induction on the derivation, whatever the guards): where [S] has the
   guard of a rule that the derivation did not have (any usage of the
   base read, any source of the node an alias reads), the other rules of
   [S] give the alias, or any usage of its source and any source of its
   target ([flows_constructor_usage], [flows_parameter_usage],
   [flows_accessor_source], [flows_argument_source]).

   The flow through the check: the tables pulled from [read_tables] are
   closed for the facts of the first rebuilt unit
   (FlambdaReaperUnboxingRefinesWithin9Proofs.read_closed); a source or an
   any source in them at a node is one of [read_tables] at its image, and
   the constructors of the call witnesses, renamed, are those of the unit
   ([poison_ok_constructor]: poison goes only to real fields). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec FlambdaReaperLeastSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec.
From OxCamlFlambda2 Require FlambdaReaperLeast FlambdaReaperLeastProofs
  FlambdaReaperSolutionProofs FlambdaReaperFixFailsSpec
  FlambdaReaperFlowProofs FlambdaReaperCallingConventionsSpec
  FlambdaReaperCallingConventionsProofs
  FlambdaReaperTypes FlambdaReaperTypesSpec
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesClosuresUnknownProofs
  FlambdaReaperUnboxingRefinesClosuresLinkProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module RSP.
  Import FlambdaReaperSolutionProofs.
  Abbreviation node_eqb_refl := node_eqb_refl (only parsing).
  Abbreviation node_eqb_eq := node_eqb_eq (only parsing).
  Abbreviation field_eqb_refl := field_eqb_refl (only parsing).
  Abbreviation field_eqb_eq := field_eqb_eq (only parsing).
  Abbreviation mem_node_In := mem_node_In (only parsing).
  Abbreviation mem_pair_In := mem_pair_In (only parsing).
End RSP.

Module RUP.
  Import FlambdaReaperUnboxingRefinesClosuresUnknownProofs.
  Abbreviation rebuild_repr_upx_link_refines_cc :=
    rebuild_repr_upx_link_refines_cc (only parsing).
  Abbreviation rebuild_repr_upx_link_observably :=
    rebuild_repr_upx_link_observably (only parsing).
  Abbreviation rebuild_repr_upx_link_local :=
    rebuild_repr_upx_link_local (only parsing).
  Abbreviation rebuild_repr_upx_link_with_types_refines_cc :=
    rebuild_repr_upx_link_with_types_refines_cc (only parsing).
  Abbreviation rebuild_repr_upx_link_with_types_local :=
    rebuild_repr_upx_link_with_types_local (only parsing).
  Abbreviation rebuild_repr_upx_link_with_types_observably :=
    rebuild_repr_upx_link_with_types_observably (only parsing).
End RUP.

(* ======================================================================== *)
(* The least tables below a closed one                                      *)
(* ======================================================================== *)

Section Covered.

Variable is_local : field -> bool.
Variable G : graph.
Variable S : solution.
Hypothesis Hc : closed is_local G S.

(* [a] flows to [b] in [S], as an alias of [b] to [a] would make it: the
   uses of [b] are those of [a], and the sources of [a] those of [b], up
   to any usage of [a] and any source of [b]. *)
Definition flows (a b : node) : Prop :=
  (s_has_usage S b = true -> s_has_usage S a = true)
  ∧ (s_any_usage S b = true -> s_any_usage S a = true)
  ∧ (∀ u, s_usages S b u = true ->
          s_usages S a u = true ∨ s_any_usage S a = true)
  ∧ (s_has_source S a = true -> s_has_source S b = true)
  ∧ (s_any_source S a = true -> s_any_source S b = true)
  ∧ (∀ s, s_sources S a s = true ->
          s_sources S b s = true ∨ s_any_source S b = true).

Lemma flows_refl (a : node) : flows a a.
Proof. repeat split; auto. Qed.

Lemma flows_trans (a b c : node) : flows a b -> flows b c -> flows a c.
Proof.
  intros (Hh1 & Ha1 & Hu1 & Hs1 & Hy1 & Hz1)
    (Hh2 & Ha2 & Hu2 & Hs2 & Hy2 & Hz2).
  repeat split; auto.
  - intros u Hu. destruct (Hu2 u Hu) as [H | H]; auto.
  - intros s Hs. destruct (Hz1 s Hs) as [H | H]; auto.
Qed.

Lemma alias_flows (to_ from : node) :
  s_alias S to_ from = true -> flows from to_.
Proof.
  intros Ha. repeat split.
  - intros H. exact (has_usage_alias _ _ _ Hc _ _ H Ha).
  - intros H. exact (any_usage_alias _ _ _ Hc _ _ H Ha).
  - intros u Hu.
    destruct (s_any_usage S from) eqn:Ef; [ right; reflexivity | left ].
    destruct (s_any_usage S to_) eqn:Et.
    + rewrite (any_usage_alias _ _ _ Hc _ _ Et Ha) in Ef. discriminate Ef.
    + exact (usages_alias _ _ _ Hc _ _ _ Hu Et Ha Ef).
  - intros H. exact (has_source_alias _ _ _ Hc _ _ H Ha).
  - intros H. exact (any_source_alias _ _ _ Hc _ _ Ha H).
  - intros s Hs.
    destruct (s_any_source S to_) eqn:Et; [ right; reflexivity | left ].
    destruct (s_any_source S from) eqn:Ef.
    + rewrite (any_source_alias _ _ _ Hc _ _ Ha Ef) in Et. discriminate Et.
    + exact (sources_alias _ _ _ Hc _ _ _ Hs Ef Ha Et).
Qed.

Lemma any_flows (a b : node) :
  s_any_usage S a = true -> s_any_source S b = true -> flows a b.
Proof.
  intros Ha Hb. repeat split; auto.
  - intros _. exact (has_usage_any _ _ _ Hc _ Ha).
  - intros _. exact (has_source_any _ _ _ Hc _ Hb).
Qed.

Lemma flows_constructor_usage (base base_use : node) (relation : field)
    (to_ from : node) :
  g_constructor G base relation from ->
  s_usages S base base_use = true ∨ s_any_usage S base = true ->
  flows base base_use ->
  g_accessor G to_ relation base_use ->
  flows from to_.
Proof.
  intros Hcons Hu Hfl Hacc.
  destruct (s_any_usage S base) eqn:Eb.
  - assert (Hsb : s_sources S base_use base = true
                  ∨ s_any_source S base_use = true).
    { destruct Hfl as (_ & _ & _ & _ & Hy & Hz).
      destruct (s_any_source S base) eqn:Es.
      - right. exact (Hy eq_refl).
      - exact (Hz _ (sources_constructor _ _ _ Hc _ _ _ Hcons Es)). }
    destruct (is_local relation) eqn:El.
    + pose proof (escaping_field_rule _ _ _ Hc _ _ _ Eb Hcons El) as Hesc.
      apply alias_flows. destruct Hsb as [Hs | Ha].
      * exact (alias_local_accessor_source _ _ _ Hc _ _ _ _ _ El Hacc Hs
                 Hcons).
      * exact (alias_escaping_reading _ _ _ Hc _ _ _ Hesc
                 (reading_field_rule _ _ _ Hc _ _ _ Ha Hacc El)).
    + pose proof (any_usage_constructor _ _ _ Hc _ _ _ Eb Hcons El) as Hf.
      destruct (s_any_source S base_use) eqn:Ea.
      * exact (any_flows _ _ Hf (any_source_accessor _ _ _ Hc _ _ _ Ea Hacc
                                   El)).
      * destruct Hsb as [Hs | Hs]; [ | discriminate Hs ].
        exact (alias_flows _ _
                 (alias_accessor_source _ _ _ Hc _ _ _ _ _ Hacc Hs Ea Hcons)).
  - destruct Hu as [Hu | Hu]; [ | discriminate Hu ].
    exact (alias_flows _ _
             (alias_constructor_usage _ _ _ Hc _ _ _ _ _ Hcons Hu Eb Hacc)).
Qed.

Lemma flows_parameter_usage (base base_use : node) (relation : nat)
    (to_ from : node) :
  g_parameter G base relation to_ ->
  s_usages S base base_use = true ∨ s_any_usage S base = true ->
  flows base base_use ->
  g_argument G from relation base_use ->
  flows from to_.
Proof.
  intros Hp Hu Hfl Harg.
  destruct (s_any_usage S base) eqn:Eb.
  - pose proof (any_source_parameter _ _ _ Hc _ _ _ Eb Hp) as Hto.
    assert (Hsb : s_sources S base_use base = true
                  ∨ s_any_source S base_use = true).
    { destruct Hfl as (_ & _ & _ & _ & Hy & Hz).
      destruct (s_any_source S base) eqn:Es.
      - right. exact (Hy eq_refl).
      - exact (Hz _ (sources_parameter _ _ _ Hc _ _ _ Hp Es)). }
    destruct (s_any_source S base_use) eqn:Ea.
    + exact (any_flows _ _ (any_usage_argument _ _ _ Hc _ _ _ Ea Harg) Hto).
    + destruct Hsb as [Hs | Hs]; [ | discriminate Hs ].
      exact (alias_flows _ _
               (alias_argument_source _ _ _ Hc _ _ _ _ _ Harg Hs Ea Hp)).
  - destruct Hu as [Hu | Hu]; [ | discriminate Hu ].
    exact (alias_flows _ _
             (alias_parameter_usage _ _ _ Hc _ _ _ _ _ Hp Hu Eb Harg)).
Qed.

Lemma flows_accessor_source (base base_source : node) (relation : field)
    (to_ from : node) :
  g_accessor G to_ relation base ->
  s_sources S base base_source = true ∨ s_any_source S base = true ->
  flows base_source base ->
  g_constructor G base_source relation from ->
  flows from to_.
Proof.
  intros Hacc Hs Hfl Hcons.
  destruct (s_any_source S base) eqn:Eb.
  - assert (Hub : s_usages S base_source base = true
                  ∨ s_any_usage S base_source = true).
    { destruct Hfl as (_ & Ha & Hu & _).
      destruct (s_any_usage S base) eqn:Eu.
      - right. exact (Ha eq_refl).
      - exact (Hu _ (usages_accessor _ _ _ Hc _ _ _ Hacc Eu)). }
    destruct (is_local relation) eqn:El.
    + pose proof (reading_field_rule _ _ _ Hc _ _ _ Eb Hacc El) as Hread.
      apply alias_flows. destruct Hub as [Hu | Ha].
      * exact (alias_local_constructor_usage _ _ _ Hc _ _ _ _ _ El Hcons Hu
                 Hacc).
      * exact (alias_escaping_reading _ _ _ Hc _ _ _
                 (escaping_field_rule _ _ _ Hc _ _ _ Ha Hcons El) Hread).
    + pose proof (any_source_accessor _ _ _ Hc _ _ _ Eb Hacc El) as Hto.
      destruct (s_any_usage S base_source) eqn:Ea.
      * exact (any_flows _ _ (any_usage_constructor _ _ _ Hc _ _ _ Ea Hcons
                                El) Hto).
      * destruct Hub as [Hu | Hu]; [ | discriminate Hu ].
        exact (alias_flows _ _
                 (alias_constructor_usage _ _ _ Hc _ _ _ _ _ Hcons Hu Ea
                    Hacc)).
  - destruct Hs as [Hs | Hs]; [ | discriminate Hs ].
    exact (alias_flows _ _
             (alias_accessor_source _ _ _ Hc _ _ _ _ _ Hacc Hs Eb Hcons)).
Qed.

Lemma flows_argument_source (base base_source : node) (relation : nat)
    (to_ from : node) :
  g_argument G from relation base ->
  s_sources S base base_source = true ∨ s_any_source S base = true ->
  flows base_source base ->
  g_parameter G base_source relation to_ ->
  flows from to_.
Proof.
  intros Harg Hs Hfl Hp.
  destruct (s_any_source S base) eqn:Eb.
  - pose proof (any_usage_argument _ _ _ Hc _ _ _ Eb Harg) as Hfrom.
    assert (Hub : s_usages S base_source base = true
                  ∨ s_any_usage S base_source = true).
    { destruct Hfl as (_ & Ha & Hu & _).
      destruct (s_any_usage S base) eqn:Eu.
      - right. exact (Ha eq_refl).
      - exact (Hu _ (usages_argument _ _ _ Hc _ _ _ Harg Eu)). }
    destruct (s_any_usage S base_source) eqn:Ea.
    + exact (any_flows _ _ Hfrom (any_source_parameter _ _ _ Hc _ _ _ Ea Hp)).
    + destruct Hub as [Hu | Hu]; [ | discriminate Hu ].
      exact (alias_flows _ _
               (alias_parameter_usage _ _ _ Hc _ _ _ _ _ Hp Hu Ea Harg)).
  - destruct Hs as [Hs | Hs]; [ | discriminate Hs ].
    exact (alias_flows _ _
             (alias_argument_source _ _ _ Hc _ _ _ _ _ Harg Hs Eb Hp)).
Qed.

(* What [S] has of a tuple that the rules derive: the tuple itself for
   the tables of uses, of sources and of fields, an alias as [flows],
   the usages and sources up to any usage and any source, with the flow
   between the two nodes. *)
Definition covered (a : atom) : Prop :=
  match a with
  | Atom_alias to_ from => flows from to_
  | Atom_any_usage x => s_any_usage S x = true
  | Atom_any_source x => s_any_source S x = true
  | Atom_has_usage x => s_has_usage S x = true
  | Atom_has_source x => s_has_source S x = true
  | Atom_usages x u =>
    (s_usages S x u = true ∨ s_any_usage S x = true) ∧ flows x u
  | Atom_sources x s =>
    (s_sources S x s = true ∨ s_any_source S x = true) ∧ flows s x
  | Atom_reading_field relation x => s_reading_field S relation x = true
  | Atom_escaping_field relation x => s_escaping_field S relation x = true
  | Atom_field_used _ _ => True
  end.

Ltac split_ih :=
  repeat match goal with
         | H : _ ∧ flows _ _ |- _ => destruct H
         end.

Lemma derivable_covered (S0 : solution) (a : atom) :
  derivable is_local G S0 a -> covered a.
Proof.
  induction 1; cbn [covered] in *; split_ih.
  - apply alias_flows. eapply (alias_input _ _ _ Hc); eassumption.
  - apply alias_flows. eapply (alias_propagate _ _ _ Hc); eassumption.
  - apply alias_flows. eapply (alias_if_any_source _ _ _ Hc); eassumption.
  - eapply flows_constructor_usage; eassumption.
  - eapply flows_constructor_usage; eassumption.
  - eapply flows_parameter_usage; eassumption.
  - eapply flows_accessor_source; eassumption.
  - eapply flows_accessor_source; eassumption.
  - apply alias_flows. eapply (alias_escaping_reading _ _ _ Hc); eassumption.
  - eapply flows_argument_source; eassumption.
  - eapply (has_usage_any _ _ _ Hc); eassumption.
  - match goal with H : flows _ _ |- _ => apply (proj1 H); assumption end.
  - eapply (has_usage_accessor _ _ _ Hc); eassumption.
  - eapply (has_usage_argument _ _ _ Hc); eassumption.
  - eapply (has_source_any _ _ _ Hc); eassumption.
  - match goal with
    | H : flows _ _ |- _ => apply (proj1 (proj2 (proj2 (proj2 H))));
                            assumption
    end.
  - eapply (has_source_constructor _ _ _ Hc); eassumption.
  - eapply (has_source_function_slot _ _ _ Hc); eassumption.
  - eapply (has_source_parameter _ _ _ Hc); eassumption.
  - eapply (any_usage_use _ _ _ Hc); eassumption.
  - match goal with H : flows _ _ |- _ => apply (proj1 (proj2 H)); assumption
    end.
  - eapply (any_usage_constructor _ _ _ Hc); eassumption.
  - eapply (any_usage_argument _ _ _ Hc); eassumption.
  - eapply (any_source_input _ _ _ Hc); eassumption.
  - eapply (any_source_zero_alloc _ _ _ Hc); eassumption.
  - eapply (any_source_if_used _ _ _ Hc); eassumption.
  - match goal with
    | H : flows _ _ |- _ =>
      apply (proj1 (proj2 (proj2 (proj2 (proj2 H))))); assumption
    end.
  - eapply (any_source_parameter _ _ _ Hc); eassumption.
  - eapply (any_source_accessor _ _ _ Hc); eassumption.
  - eapply (any_source_use _ _ _ Hc); eassumption.
  - eapply (any_usage_input _ _ _ Hc); eassumption.
  - split; [ | apply flows_refl ].
    match goal with |- _ ∨ s_any_usage S ?b = true =>
      destruct (s_any_usage S b) eqn:E; [ right; reflexivity | left ] end.
    eapply (usages_accessor _ _ _ Hc); eassumption.
  - split; [ | apply flows_refl ].
    match goal with |- _ ∨ s_any_usage S ?b = true =>
      destruct (s_any_usage S b) eqn:E; [ right; reflexivity | left ] end.
    eapply (usages_argument _ _ _ Hc); eassumption.
  - match goal with
    | Hu : s_usages S ?t ?u = true ∨ s_any_usage S ?t = true,
      Hf1 : flows ?t ?u, Hf2 : flows ?f ?t |- _ =>
      split; [ | exact (flows_trans _ _ _ Hf2 Hf1) ];
      destruct Hf2 as (_ & Ha & Hus & _);
      destruct Hu as [Hu | Hu]; [ exact (Hus _ Hu) | right; exact (Ha Hu) ]
    end.
  - split; [ | apply flows_refl ].
    match goal with |- _ ∨ s_any_source S ?b = true =>
      destruct (s_any_source S b) eqn:E; [ right; reflexivity | left ] end.
    eapply (sources_constructor _ _ _ Hc); eassumption.
  - split; [ | apply flows_refl ].
    match goal with |- _ ∨ s_any_source S ?b = true =>
      destruct (s_any_source S b) eqn:E; [ right; reflexivity | left ] end.
    eapply (sources_parameter _ _ _ Hc); eassumption.
  - match goal with
    | Hs : s_sources S ?f ?s = true ∨ s_any_source S ?f = true,
      Hf1 : flows ?s ?f, Hf2 : flows ?f ?t |- _ =>
      split; [ | exact (flows_trans _ _ _ Hf1 Hf2) ];
      destruct Hf2 as (_ & _ & _ & _ & Ha & Hss);
      destruct Hs as [Hs | Hs]; [ exact (Hss _ Hs) | right; exact (Ha Hs) ]
    end.
  - eapply (escaping_field_rule _ _ _ Hc); eassumption.
  - eapply (reading_field_rule _ _ _ Hc); eassumption.
  - exact I.
  - exact I.
  - exact I.
  - exact I.
Qed.

End Covered.

(* What the least tables have, a closed solution covers. *)
Lemma least_covered (is_local : field -> bool) (F1 : facts) (T1 : tables)
    (S : solution) (a : atom) :
  least_solution is_local F1 T1 ->
  closed is_local (graph_of_facts F1) S ->
  holds (solution_of_tables T1) a = true -> covered S a.
Proof.
  intros Hl Hc Ha.
  exact (derivable_covered is_local _ S Hc (solution_of_tables T1) a
           (FlambdaReaperLeastProofs.least_derivable is_local F1 T1 Hl a
              Ha)).
Qed.

(* ======================================================================== *)
(* The flow                                                                 *)
(* ======================================================================== *)

Lemma existsb_sources (T : tables) (n : node) (P : node -> bool) :
  existsb (fun '(x, a) => node_eqb x n && P a) (t_sources T) = true
  <-> ∃ a, mem_pair n a (t_sources T) = true ∧ P a = true.
Proof.
  rewrite existsb_exists. split.
  - intros ([x a] & Hin & H). apply andb_prop in H as [Hx Ha].
    apply RSP.node_eqb_eq in Hx. subst x.
    exists a. split; [ apply RSP.mem_pair_In; exact Hin | exact Ha ].
  - intros (a & Hm & Ha). exists (n, a). split.
    + apply RSP.mem_pair_In. exact Hm.
    + cbn beta iota. rewrite RSP.node_eqb_refl. exact Ha.
Qed.

(* The flow at [f] carries over to other facts and tables where each
   source carries over with its witnesses, or [f] has any source
   there. *)
Lemma flow_reach2_transfer (F1 F : facts) (T1 T : tables) (known : bool)
    (f : variable) (id : code_id) :
  (mem_node (Node_variable f) (t_any_source T1) = true ->
   mem_node (Node_variable f) (t_any_source T) = true) ->
  (∀ a, mem_pair (Node_variable f) a (t_sources T1) = true ->
        mem_node (Node_variable f) (t_any_source T) = true
        ∨ ∃ b, mem_pair (Node_variable f) b (t_sources T) = true
               ∧ (alloc_has_code F1 a id = true ->
                  alloc_has_code F b id = true)
               ∧ (alloc_unknown_code F1 a id = true ->
                  alloc_unknown_code F b id = true)) ->
  flow_reach2 F1 T1 known f id = true -> flow_reach2 F T known f id = true.
Proof.
  intros Ha Hs.
  assert (Hk : existsb
                 (fun '(x, a) =>
                    node_eqb x (Node_variable f) && alloc_has_code F1 a id)
                 (t_sources T1) = true ->
               mem_node (Node_variable f) (t_any_source T) = true
               ∨ existsb
                   (fun '(x, a) =>
                      node_eqb x (Node_variable f) && alloc_has_code F a id)
                   (t_sources T) = true).
  { intros H.
    destruct (proj1 (existsb_sources T1 _ (fun a => alloc_has_code F1 a id))
                H) as (a & Hm & Hp).
    destruct (Hs a Hm) as [Hany | (b & Hb & Hh & _)]; [ left; exact Hany | ].
    right.
    exact (proj2 (existsb_sources T _ (fun a => alloc_has_code F a id))
             (ex_intro _ b (conj Hb (Hh Hp)))). }
  assert (Hu : existsb
                 (fun '(x, a) =>
                    node_eqb x (Node_variable f)
                    && alloc_unknown_code F1 a id)
                 (t_sources T1) = true ->
               mem_node (Node_variable f) (t_any_source T) = true
               ∨ existsb
                   (fun '(x, a) =>
                      node_eqb x (Node_variable f)
                      && alloc_unknown_code F a id)
                   (t_sources T) = true).
  { intros H.
    destruct (proj1 (existsb_sources T1 _
                       (fun a => alloc_unknown_code F1 a id)) H)
      as (a & Hm & Hp).
    destruct (Hs a Hm) as [Hany | (b & Hb & _ & Hh)]; [ left; exact Hany | ].
    right.
    exact (proj2 (existsb_sources T _ (fun a => alloc_unknown_code F a id))
             (ex_intro _ b (conj Hb (Hh Hp)))). }
  destruct known; unfold flow_reach2, flow_reach_u, flow_reach;
    cbv beta iota.
  - intros H. apply orb_true_iff in H as [H | H].
    + rewrite (Ha H). reflexivity.
    + destruct (Hk H) as [H' | H']; rewrite H'; [ reflexivity | ].
      apply orb_true_r.
  - intros H. apply orb_true_iff in H as [H | H];
      [ apply orb_true_iff in H as [H | H] | ].
    + rewrite (Ha H). reflexivity.
    + destruct (Hk H) as [H' | H']; rewrite H'; [ reflexivity | ].
      rewrite orb_true_r. reflexivity.
    + destruct (Hu H) as [H' | H']; rewrite H'; [ reflexivity | ].
      apply orb_true_r.
Qed.

Theorem least_flow_below : least_flow_below_statement.
Proof.
  intros is_local F1 T1 T' known f id Hl Hc.
  apply flow_reach2_transfer.
  - intros Hm.
    exact (least_covered is_local F1 T1 _ (Atom_any_source (Node_variable f))
             Hl Hc Hm).
  - intros a Hm.
    destruct (least_covered is_local F1 T1 _
                (Atom_sources (Node_variable f) a) Hl Hc Hm)
      as [[Hs | Hs] _]; [ right | left; exact Hs ].
    exists a. split; [ exact Hs | split; auto ].
Qed.

(* ======================================================================== *)
(* The nodes of no fact                                                     *)
(* ======================================================================== *)

Ltac pick_flat :=
  match goal with
  | H : In ?t ?l |- In ?x (flat_map ?g ?l) =>
    apply in_flat_map; exists t; split; [ exact H | cbn; solve [ auto 6 ] ]
  | H : In ?x ?l |- In ?x ?l => exact H
  end.

Ltac in_facts :=
  unfold nodes_of_facts; repeat rewrite in_app_iff;
  repeat (first [ left; pick_flat | right ]); try pick_flat.

Ltac graph_facts :=
  cbn [graph_of_facts g_alias g_use g_accessor g_constructor g_argument
       g_parameter g_propagate g_alias_if_any_source g_any_usage
       g_any_source g_any_source_if_used g_zero_alloc_source] in *.

(* The target of an alias that the rules derive is a node of the facts. *)
Lemma alias_to_in (is_local : field -> bool) (F : facts) (S0 : solution)
    (to_ from : node) :
  derivable is_local (graph_of_facts F) S0 (Atom_alias to_ from) ->
  In to_ (nodes_of_facts F).
Proof.
  intros H. inversion H; subst; clear H; graph_facts;
    try solve [ in_facts ].
  all: match goal with
       | Hr : derivable _ _ _ (Atom_reading_field _ _) |- _ =>
         inversion Hr; subst; graph_facts; solve [ in_facts ]
       end.
Qed.

Lemma any_source_in (is_local : field -> bool) (F : facts) (S0 : solution)
    (x : node) :
  derivable is_local (graph_of_facts F) S0 (Atom_any_source x) ->
  In x (nodes_of_facts F).
Proof.
  intros H. inversion H; subst; clear H; graph_facts;
    try solve [ in_facts ].
  all: eapply alias_to_in; eassumption.
Qed.

Lemma sources_in (is_local : field -> bool) (F : facts) (S0 : solution)
    (x s : node) :
  derivable is_local (graph_of_facts F) S0 (Atom_sources x s) ->
  In x (nodes_of_facts F).
Proof.
  intros H. inversion H; subst; clear H; graph_facts;
    try solve [ in_facts ].
  all: eapply alias_to_in; eassumption.
Qed.

Theorem least_absent_flow : least_absent_flow_statement.
Proof.
  intros is_local F1 T1 known f id Hl Hn.
  destruct (flow_reach2 F1 T1 known f id) eqn:E; [ exfalso | reflexivity ].
  assert (Hno : ∀ a, holds (solution_of_tables T1) a = true ->
                     (a = Atom_any_source (Node_variable f)
                      ∨ ∃ s, a = Atom_sources (Node_variable f) s) ->
                     False).
  { intros a Ha Heq.
    pose proof (FlambdaReaperLeastProofs.least_derivable is_local F1 T1 Hl a
                  Ha) as Hd.
    assert (Hin : In (Node_variable f) (nodes_of_facts F1)).
    { destruct Heq as [-> | (s & ->)];
        [ eapply any_source_in | eapply sources_in ]; eassumption. }
    apply RSP.mem_node_In in Hin. rewrite Hin in Hn. discriminate Hn. }
  assert (Hz : flow_reach2 F1 FlambdaReaperLeast.empty_tables known f id
               = false) by (destruct known; reflexivity).
  apply (flow_reach2_transfer F1 F1 T1 FlambdaReaperLeast.empty_tables known
           f id) in E; [ rewrite Hz in E; discriminate E | | ].
  - intros Ha. exfalso.
    exact (Hno (Atom_any_source (Node_variable f)) Ha (or_introl eq_refl)).
  - intros a Ha. exfalso.
    exact (Hno (Atom_sources (Node_variable f) a) Ha
             (or_intror (ex_intro _ a eq_refl))).
Qed.

(* ======================================================================== *)
(* The renaming and the poison                                              *)
(* ======================================================================== *)

Lemma preimage_renamed (r : list (node * node)) (n m : node) :
  In n (preimage r m) -> renamed r n = m.
Proof.
  unfold preimage. intros H. apply filter_In in H as [_ H].
  apply RSP.node_eqb_eq in H. exact H.
Qed.

Lemma pull_any_source (r : list (node * node)) (T : tables) (n : node) :
  mem_node n (t_any_source (pull_tables r T)) = true ->
  mem_node (renamed r n) (t_any_source T) = true.
Proof.
  intros H. apply RSP.mem_node_In in H. apply RSP.mem_node_In.
  cbn [pull_tables t_any_source] in H.
  apply in_flat_map in H as (m & Hm & Hn).
  rewrite (preimage_renamed r n m Hn). exact Hm.
Qed.

Lemma pull_sources (r : list (node * node)) (T : tables) (n a : node) :
  mem_pair n a (t_sources (pull_tables r T)) = true ->
  mem_pair (renamed r n) (renamed r a) (t_sources T) = true.
Proof.
  intros H. apply RSP.mem_pair_In in H. apply RSP.mem_pair_In.
  cbn [pull_tables t_sources] in H.
  apply in_flat_map in H as ([x y] & Hxy & Hin). cbv beta iota in Hin.
  apply in_prod_iff in Hin as [Hn Ha].
  rewrite (preimage_renamed _ _ _ Hn), (preimage_renamed _ _ _ Ha).
  exact Hxy.
Qed.

(* [renaming_ok] leaves the code ids. *)
Lemma renamed_code_id (r : list (node * node)) (e : expr) (id : code_id) :
  renaming_ok r e = true -> renamed r (Node_code_id id) = Node_code_id id.
Proof.
  unfold renaming_ok, renamed. induction r as [ | [a m] r IH ]; intros H;
    [ reflexivity | ].
  cbn in H |- *. apply andb_prop in H as [Ha Hr].
  destruct (node_eqb a (Node_code_id id)) eqn:E.
  - apply RSP.node_eqb_eq in E. subst a. discriminate Ha.
  - exact (IH Hr).
Qed.

(* A constructor of a field that is not real of the facts that pass
   [facts_poison_ok] is one of [F]: poison goes only to real fields. *)
Lemma poison_ok_constructor (is_local : field -> bool) (F : facts)
    (T : tables) (FF : facts) (b : node) (relation : field) (w : node) :
  facts_poison_ok is_local F T FF = true ->
  In (b, relation, w) (f_constructor FF) ->
  is_real_field relation = false ->
  In (b, relation, w) (f_constructor F).
Proof.
  unfold facts_poison_ok. intros H Hin Hreal.
  repeat match type of H with
         | (_ && _) = true => apply andb_prop in H as [H ?]
         end.
  match goal with
  | Hk : forallb _ (f_constructor FF) = true |- _ => rename Hk into Hcons
  end.
  rewrite forallb_forall in Hcons. specialize (Hcons _ Hin).
  cbv beta iota in Hcons. apply orb_prop in Hcons as [Hcons | Hcons].
  - unfold inb in Hcons.
    destruct in_dec; [ assumption | discriminate Hcons ].
  - unfold poison_constructor_ok in Hcons.
    rewrite Hreal, andb_false_r in Hcons. discriminate Hcons.
Qed.

Lemma poison_ok_any_source (is_local : field -> bool) (F : facts)
    (T : tables) (FF : facts) (w : node) :
  facts_poison_ok is_local F T FF = true ->
  In w (f_any_source FF) -> In w (f_any_source F).
Proof.
  unfold facts_poison_ok. intros H Hin.
  repeat match type of H with
         | (_ && _) = true => apply andb_prop in H as [H ?]
         end.
  match goal with
  | Hk : list_within node_eq_dec (f_any_source FF) _ = true |- _ =>
    unfold list_within in Hk; rewrite forallb_forall in Hk;
    specialize (Hk _ Hin); destruct in_dec; [ assumption | discriminate Hk ]
  end.
Qed.

Lemma rename_constructor (r : list (node * node)) (F1 : facts) (b : node)
    (relation : field) (w : node) :
  In (b, relation, w) (f_constructor F1) ->
  In (renamed r b, relation, renamed r w) (f_constructor (rename_facts r F1)).
Proof.
  intros Hin.
  change (f_constructor (rename_facts r F1))
    with (map (fun '(a, f, b) => (renamed r a, f, renamed r b))
            (f_constructor F1)).
  exact (in_map (fun '(a, f, b) => (renamed r a, f, renamed r b)) _ _ Hin).
Qed.

Lemma rename_any_source (r : list (node * node)) (F1 : facts) (w : node) :
  In w (f_any_source F1) -> In (renamed r w) (f_any_source (rename_facts r F1)).
Proof.
  intros Hin. change (f_any_source (rename_facts r F1))
    with (map (renamed r) (f_any_source F1)).
  exact (in_map _ _ _ Hin).
Qed.

Section Transfer.

Variable is_local : field -> bool.
Variable r : list (node * node).
Variable e : expr.
Variable F1 F : facts.
Variable T : tables.
Hypothesis Hok : renaming_ok r e = true.
Hypothesis Hfp : facts_poison_ok is_local F T (rename_facts r F1) = true.

Lemma transfer_constructor (b : node) (relation : field) (w : node) :
  In (b, relation, w) (f_constructor F1) ->
  is_real_field relation = false ->
  In (renamed r b, relation, renamed r w) (f_constructor F).
Proof.
  intros Hin Hreal.
  exact (poison_ok_constructor is_local F T _ _ _ _ Hfp
           (rename_constructor r F1 _ _ _ Hin) Hreal).
Qed.

(* The code id named by a witness, through the constructor of its field
   [Field_code_id_of_call_witness]. *)
Lemma transfer_code_id (w : node) (id : code_id) :
  existsb
    (fun '(w', relation', c) =>
       node_eqb w' w && field_eqb relation' Field_code_id_of_call_witness
       && node_eqb c (Node_code_id id))
    (f_constructor F1) = true ->
  existsb
    (fun '(w', relation', c) =>
       node_eqb w' (renamed r w)
       && field_eqb relation' Field_code_id_of_call_witness
       && node_eqb c (Node_code_id id))
    (f_constructor F) = true.
Proof.
  intros H. apply existsb_exists in H as ([[w' rel'] c] & Hin & H).
  apply andb_prop in H as [H Hc]. apply andb_prop in H as [Hw Hr].
  apply RSP.node_eqb_eq in Hw, Hc. apply RSP.field_eqb_eq in Hr.
  subst w' rel' c.
  apply existsb_exists.
  exists (renamed r w, Field_code_id_of_call_witness, Node_code_id id).
  split.
  - rewrite <- (renamed_code_id r e id Hok).
    exact (transfer_constructor _ _ _ Hin eq_refl).
  - cbv beta iota. rewrite RSP.node_eqb_refl, RSP.field_eqb_refl,
      RSP.node_eqb_refl. reflexivity.
Qed.

Lemma transfer_alloc_has_code (a : node) (id : code_id) :
  alloc_has_code F1 a id = true -> alloc_has_code F (renamed r a) id = true.
Proof.
  unfold alloc_has_code. intros H.
  apply existsb_exists in H as ([[b rel] w] & Hin & H).
  apply andb_prop in H as [H Hor]. apply andb_prop in H as [Hb Hr].
  apply RSP.node_eqb_eq in Hb. apply RSP.field_eqb_eq in Hr. subst b rel.
  apply existsb_exists.
  exists (renamed r a, Field_call_witness Known_arity_code_pointer,
          renamed r w).
  split; [ exact (transfer_constructor _ _ _ Hin eq_refl) | ].
  cbv beta iota. rewrite RSP.node_eqb_refl, RSP.field_eqb_refl. cbn [andb].
  apply orb_prop in Hor as [Hor | Hor]; apply orb_true_iff; [ left | right ].
  - apply RSP.mem_node_In in Hor. apply RSP.mem_node_In.
    exact (poison_ok_any_source is_local F T _ _ Hfp
             (rename_any_source r F1 w Hor)).
  - exact (transfer_code_id w id Hor).
Qed.

Lemma transfer_alloc_unknown_code (a : node) (id : code_id) :
  alloc_unknown_code F1 a id = true ->
  alloc_unknown_code F (renamed r a) id = true.
Proof.
  unfold alloc_unknown_code. intros H.
  apply existsb_exists in H as ([[b rel] w] & Hin & H).
  apply andb_prop in H as [H Hor]. apply andb_prop in H as [Hb Hr].
  apply RSP.node_eqb_eq in Hb. apply RSP.field_eqb_eq in Hr. subst b rel.
  apply existsb_exists.
  exists (renamed r a, Field_call_witness Unknown_arity_code_pointer,
          renamed r w).
  split; [ exact (transfer_constructor _ _ _ Hin eq_refl) | ].
  cbv beta iota. rewrite RSP.node_eqb_refl, RSP.field_eqb_refl. cbn [andb].
  exact (transfer_code_id w id Hor).
Qed.

End Transfer.

Theorem read_flow_within : read_flow_within_statement.
Proof.
  intros is_local r F1 F T T1 e known f id Hl Hw Hc Hlr Hok Hf Hreach.
  destruct (FlambdaReaperUnboxingRefinesWithin9Proofs.read_closed is_local r
              F1 F T Hw Hc Hlr) as [Hcl _].
  pose proof (least_flow_below is_local F1 T1 _ known f id Hl Hcl Hreach)
    as H.
  assert (Hfp : facts_poison_ok is_local F T (rename_facts r F1) = true).
  { unfold analysis_within_read in Hw. apply andb_prop in Hw as [_ Hw].
    exact Hw. }
  revert H. apply flow_reach2_transfer.
  - intros Ha. apply pull_any_source in Ha. rewrite Hf in Ha. exact Ha.
  - intros a Ha. right. exists (renamed r a).
    apply pull_sources in Ha. rewrite Hf in Ha.
    split; [ exact Ha | split ].
    + exact (transfer_alloc_has_code is_local r e F1 F T Hok Hfp a id).
    + exact (transfer_alloc_unknown_code is_local r e F1 F T Hok Hfp a id).
Qed.

(* ======================================================================== *)
(* The link                                                                 *)
(* ======================================================================== *)

Theorem read_link_upx_link : read_link_upx_link_statement.
Proof.
  intros is_local r F1 F T T1 e up cc Hl Hw Hc Hlr Hok Hrl.
  unfold upx_link, upx_reach_in_table. unfold read_link in Hrl.
  rewrite forallb_forall in Hrl |- *. intros ap Hap.
  specialize (Hrl ap Hap). cbv beta in Hrl |- *.
  destruct (ap_callee ap) as [f | s | c]; try reflexivity.
  destruct (ap_call_kind ap); try reflexivity.
  cbv iota in Hrl |- *.
  apply forallb_forall. intros [id md] Hid. cbv beta iota.
  destruct (up id && flow_reach2 F1 T1 false f id) eqn:E; [ | reflexivity ].
  apply andb_prop in E as [Hup Hreach]. cbn [negb orb].
  destruct (mem_node (Node_variable f) (nodes_of_facts F1)) eqn:En.
  - cbn [negb orb] in Hrl. apply andb_prop in Hrl as [Hren Hrest].
    apply RSP.node_eqb_eq in Hren.
    rewrite forallb_forall in Hrest. specialize (Hrest _ Hid).
    cbv beta iota in Hrest.
    rewrite Hup, (read_flow_within is_local r F1 F T T1 e false f id Hl Hw
                    Hc Hlr Hok Hren Hreach) in Hrest.
    exact Hrest.
  - rewrite (least_absent_flow is_local F1 T1 false f id Hl En) in Hreach.
    discriminate Hreach.
Qed.

(* ======================================================================== *)
(* The check from the tables of the unit                                    *)
(* ======================================================================== *)

Lemma paired_unknown (F : facts) (a : node) (id : code_id) :
  witnesses_paired F = true ->
  alloc_has_code F a id = true -> alloc_unknown_code F a id = true.
Proof.
  intros Hp H. unfold alloc_has_code in H.
  apply existsb_exists in H as ([[b rel] w] & Hin & H).
  apply andb_prop in H as [H Hor]. apply andb_prop in H as [Hb Hrel].
  apply RSP.node_eqb_eq in Hb. apply RSP.field_eqb_eq in Hrel.
  subst b rel.
  unfold witnesses_paired in Hp. rewrite forallb_forall in Hp.
  specialize (Hp _ Hin). cbv beta iota in Hp.
  rewrite RSP.field_eqb_refl in Hp. cbn [negb orb] in Hp.
  apply andb_prop in Hp as [Hna Hall].
  apply orb_prop in Hor as [Hany | Hex].
  - rewrite Hany in Hna. discriminate Hna.
  - apply existsb_exists in Hex as ([[w' rel'] c] & Hin' & Hex).
    apply andb_prop in Hex as [Hex Hc]. apply andb_prop in Hex as [Hw Hr].
    rewrite forallb_forall in Hall. specialize (Hall _ Hin').
    cbv beta iota in Hall. rewrite Hw, Hr in Hall. cbn [andb negb orb] in Hall.
    apply RSP.node_eqb_eq in Hc. subst c. exact Hall.
Qed.

(* At a callee with a use and no any source in [T], the flow read off the
   tables with poison comes from a source whose witness of unknown arity
   names the code. *)
Lemma poisoned_unknown_source (F : facts) (T : tables) (f : variable)
    (id : code_id) :
  witnesses_paired F = true ->
  mem_node (Node_variable f) (t_has_usage T) = true ->
  mem_node (Node_variable f) (t_any_source T) = false ->
  flow_reach2 F (poisoned_tables F T) false f id = true ->
  ∃ a, mem_pair (Node_variable f) a (t_sources T) = true
       ∧ alloc_unknown_code F a id = true.
Proof.
  intros Hp Hu Hna. unfold flow_reach2, flow_reach_u, flow_reach.
  cbv beta iota. intros H.
  apply orb_true_iff in H as [H | H]; [ apply orb_true_iff in H as [H | H] | ].
  - exfalso. cbn [poisoned_tables t_any_source] in H.
    unfold mem_node in H. rewrite existsb_app in H.
    apply orb_true_iff in H as [H | H];
      [ unfold mem_node in Hna; rewrite H in Hna; discriminate Hna | ].
    apply existsb_exists in H as (n & Hin & Hn).
    apply RSP.node_eqb_eq in Hn. subst n.
    unfold unused_nodes in Hin. apply filter_In in Hin as [_ Hin].
    rewrite Hu in Hin. discriminate Hin.
  - destruct (proj1 (existsb_sources T _ (fun a => alloc_has_code F a id)) H)
      as (a & Hm & Hk).
    exists a. split; [ exact Hm | exact (paired_unknown F a id Hp Hk) ].
  - exact (proj1 (existsb_sources T _ (fun a => alloc_unknown_code F a id))
             H).
Qed.

(* At a live call of unknown arity, the node that reads the call witness
   of unknown arity off the callee has a use: the witness of the call is
   used, and so is that node, an alias of it where the call is live (as in
   FlambdaReaperUnboxingRefinesClosuresLinkProofs.unknown_call_chain). *)
Lemma unknown_call_reader (is_local : field -> bool) (G : graph)
    (S : solution) (noted : symbol -> Prop) (codes : list (code_id * code))
    (ctx : option code_id) (ce : finite_map (list node)) (ap : apply_expr)
    (f : variable) :
  closed is_local G S ->
  FlambdaReaperFlowProofs.apply_edges G noted codes ctx ce ap ->
  match ctx with
  | None => True
  | Some c => s_any_usage S (Node_code_id c) = true
  end ->
  ap_callee ap = Var f ->
  ap_call_kind ap = Indirect_unknown_arity ->
  ∃ apply_node : node,
    s_has_usage S apply_node = true
    ∧ g_accessor G apply_node (Field_call_witness Unknown_arity_code_pointer)
        (Node_variable f).
Proof.
  intros Hcl Hae Hctx Hcallee Hkind.
  destruct Hae as (_ & _ & _ & returns & exn & _ & _ & Hcall).
  unfold FlambdaReaperFlowProofs.call_edges in Hcall. rewrite Hkind in Hcall.
  destruct Hcall
    as (ws & apply_node & called & Hlen & Hchain & Hany & Halias & Hacc).
  rewrite Hcallee in Hacc. cbn [node_of_simple] in Hacc.
  assert (Hgroups : ∃ g gs, FlambdaReaperFlowProofs.call_groups ap = g :: gs).
  { unfold FlambdaReaperFlowProofs.call_groups, at_least_one_group.
    destruct (group_by_parameter _ _) as [ | g gs]; eexists _, _;
      reflexivity. }
  destruct Hgroups as (g & gs & Hg). rewrite Hg in Hlen, Hchain.
  destruct ws as [ | w ws]; [ discriminate Hlen | ].
  cbn [combine FlambdaReaperFlowProofs.caller_chain_edges] in Hchain.
  destruct Hchain as (_ & _ & Hcalled & _).
  assert (Hw : s_has_usage S w = true).
  { apply (has_usage_accessor _ _ _ Hcl called Field_code_id_of_call_witness
             w); [ | exact Hcalled ].
    apply (has_usage_any _ _ _ Hcl). apply (any_usage_input _ _ _ Hcl).
    exact Hany. }
  assert (Hal : s_alias S w apply_node = true).
  { specialize (Halias w eq_refl).
    destruct ctx as [c | ];
      cbn [FlambdaReaperFlowProofs.cond_alias_edge] in Halias.
    - exact (alias_propagate _ _ _ Hcl _ _ _ Hctx Halias).
    - exact (alias_input _ _ _ Hcl _ _ Halias). }
  exists apply_node. split; [ exact (has_usage_alias _ _ _ Hcl _ _ Hw Hal) | ].
  exact Hacc.
Qed.

(* So a live call of unknown arity gives its callee a use. *)
Lemma unknown_callee_used (is_local : field -> bool) (G : graph)
    (S : solution) (noted : symbol -> Prop) (codes : list (code_id * code))
    (ctx : option code_id) (ce : finite_map (list node)) (ap : apply_expr)
    (f : variable) :
  closed is_local G S ->
  FlambdaReaperFlowProofs.apply_edges G noted codes ctx ce ap ->
  match ctx with
  | None => True
  | Some c => s_any_usage S (Node_code_id c) = true
  end ->
  ap_callee ap = Var f ->
  ap_call_kind ap = Indirect_unknown_arity ->
  s_has_usage S (Node_variable f) = true.
Proof.
  intros Hcl Hae Hctx Hcallee Hkind.
  destruct (unknown_call_reader is_local G S noted codes ctx ce ap f Hcl Hae
              Hctx Hcallee Hkind) as (apply_node & Hap & Hacc).
  exact (has_usage_accessor _ _ _ Hcl _ _ _ Hap Hacc).
Qed.

(* So the callee of a call of unknown arity of [live_calls] has a use in
   closed tables. *)
Lemma live_callee_used (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (ap : apply_expr) (f : variable) :
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e ->
  ap_callee ap = Var f ->
  ap_call_kind ap = Indirect_unknown_arity ->
  mem_node (Node_variable f) (t_has_usage T) = true.
Proof.
  intros Hfrag Hclosed Hlive Hcallee Hkind.
  destruct (FlambdaReaperFlowProofs.traverse_unit_facts flag u e True Hfrag
              (or_introl I))
    as (noted & deps & cds & Hedges & _).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound is_local _ _
                Hclosed) as Hcl.
  destruct (proj1 (FlambdaReaperUnboxingRefinesClosuresLinkProofs
                   .live_calls_edges _ _ _ _ _ _ _ _ _
                     (fun c => mem_node (Node_code_id c) (t_any_usage T)))
              e None _ Hedges ap Hlive)
    as (ctx & ce & Hae & Hctx).
  assert (Hctx' :
            match ctx with
            | None => True
            | Some c =>
              s_any_usage (solution_of_tables T) (Node_code_id c) = true
            end).
  { destruct Hctx as [-> | Hctx]; [ exact I | ].
    destruct ctx; [ exact Hctx | exact I ]. }
  exact (unknown_callee_used is_local _ _ noted _ ctx ce ap f Hcl Hae Hctx'
           Hcallee Hkind).
Qed.

(* The callee of a call of [e] is a variable of [e]. *)
Lemma calls_callee_variables :
  (∀ e : expr, ∀ ap, ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
     ∀ x, x ∈ variables_in_simple (ap_callee ap) -> x ∈ variables_of e)
  ∧ (∀ h : continuation_handler,
       ∀ ap, ap ∈ FlambdaReaperFixFailsSpec.handler_calls_of h ->
       ∀ x, x ∈ variables_in_simple (ap_callee ap) ->
       x ∈ variables_in_handler h).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros y kind d body IH ap Hap x Hx.
    cbn [FlambdaReaperFixFailsSpec.calls_of variables_of] in *.
    right. apply in_or_app. right. exact (IH ap Hap x Hx).
  - intros bindings body IHcode IH ap Hap x Hx.
    cbn [FlambdaReaperFixFailsSpec.calls_of variables_of] in *.
    apply in_app_or in Hap as [Hap | Hap];
      [ apply in_or_app; left | apply in_or_app; right;
                                exact (IH ap Hap x Hx) ].
    apply in_flat_map in Hap as (b & Hb & Hap).
    apply in_flat_map. exists b. split; [ exact Hb | ].
    destruct b as [id c | id | s const];
      cbn [FlambdaReaperFixFailsSpec.binding_calls_of] in Hap;
      [ | destruct Hap | destruct Hap ].
    destruct c as [params mc ret exn md body'].
    cbn [FlambdaReaperFixFailsSpec.code_calls_of variables_in_binding
         variables_in_code] in *.
    right. apply in_or_app. right.
    exact (IHcode id (Code params mc ret exn md body') Hb ap Hap x Hx).
  - intros k h body IHh IH ap Hap x Hx.
    cbn [FlambdaReaperFixFailsSpec.calls_of variables_of] in *.
    apply in_app_or in Hap as [Hap | Hap]; apply in_or_app;
      [ left; exact (IHh ap Hap x Hx) | right; exact (IH ap Hap x Hx) ].
  - intros handlers body IHh IH ap Hap x Hx.
    cbn [FlambdaReaperFixFailsSpec.calls_of variables_of] in *.
    apply in_app_or in Hap as [Hap | Hap];
      [ apply in_or_app; left | apply in_or_app; right;
                                exact (IH ap Hap x Hx) ].
    apply in_flat_map in Hap as ([k h] & Hkh & Hap).
    apply in_flat_map. exists (k, h). split; [ exact Hkh | ].
    exact (IHh k h Hkh ap Hap x Hx).
  - intros ap0 ap Hap x Hx.
    cbn [FlambdaReaperFixFailsSpec.calls_of variables_of] in *.
    destruct Hap as [<- | []].
    unfold variables_in_apply. apply in_or_app. left. exact Hx.
  - intros ac ap [].
  - intros scrutinee arms ap [].
  - intros ap [].
  - intros params md handler IH ap Hap x Hx.
    cbn [FlambdaReaperFixFailsSpec.handler_calls_of variables_in_handler]
      in *.
    apply in_or_app. right. exact (IH ap Hap x Hx).
Qed.

(* [renaming_ok] keeps the variables of [e]. *)
Lemma renamed_variable (r : list (node * node)) (e : expr) (x : variable) :
  renaming_ok r e = true -> x ∈ variables_of e ->
  renamed r (Node_variable x) = Node_variable x.
Proof.
  intros H Hx. unfold renaming_ok in H. unfold renamed.
  induction r as [ | [a m] r IH ]; [ reflexivity | ].
  cbn in H |- *. apply andb_prop in H as [Ha Hr].
  destruct (node_eqb a (Node_variable x)) eqn:E; [ | exact (IH Hr) ].
  apply RSP.node_eqb_eq in E. subst a. exfalso.
  assert (Hin : among x (variables_of e) = true).
  { unfold among. apply existsb_exists. exists x.
    split; [ exact Hx | apply Pos.eqb_refl ]. }
  rewrite Hin in Ha. discriminate Ha.
Qed.

Theorem unknown_usage_in_table : unknown_usage_in_table_statement.
Proof.
  intros flag is_local u e T cc ap f x id Hslots Hfrag Hclosed Hccc Hlive
    Hcallee Hkind Hx Halloc.
  destruct (FlambdaReaperFlowProofs.traverse_unit_facts flag u e True Hfrag
              (or_introl I))
    as (noted & deps & cds & Hedges & _).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound is_local _ _
                Hclosed) as Hcl.
  destruct (FlambdaReaperCallingConventionsProofs.check_cc_closed_sound _ _ _
              Hccc) as [ccw Hcc].
  destruct (proj1 (FlambdaReaperUnboxingRefinesClosuresLinkProofs
                   .live_calls_edges _ _ _ _ _ _ _ _ _
                     (fun c => mem_node (Node_code_id c) (t_any_usage T)))
              e None _ Hedges ap Hlive)
    as (ctx & ce & Hae & Hctx).
  assert (Hctx' :
            match ctx with
            | None => True
            | Some c =>
              s_any_usage (solution_of_tables T) (Node_code_id c) = true
            end).
  { destruct Hctx as [-> | Hctx]; [ exact I | ].
    destruct ctx; [ exact Hctx | exact I ]. }
  destruct (unknown_call_reader is_local _ _ noted _ ctx ce ap f Hcl Hae Hctx'
              Hcallee Hkind) as (apply_node & Hap & Hacc).
  unfold alloc_unknown_code in Halloc.
  apply existsb_exists in Halloc as ([[b rel] w] & Hin1 & H1).
  apply andb_true_iff in H1 as [H1 Hex].
  apply andb_true_iff in H1 as [Hb Hrel].
  apply RSP.node_eqb_eq in Hb. apply RSP.field_eqb_eq in Hrel. subst b rel.
  apply existsb_exists in Hex as ([[w' rel'] c] & Hin2 & H2).
  apply andb_true_iff in H2 as [H2 Hc].
  apply andb_true_iff in H2 as [Hw Hrel'].
  apply RSP.node_eqb_eq in Hw, Hc. apply RSP.field_eqb_eq in Hrel'.
  subst w' rel' c.
  assert (Hwu : s_has_usage (solution_of_tables T) w = true).
  { destruct (s_any_usage (solution_of_tables T) x) eqn:Ex.
    - assert (Hl : is_local (Field_call_witness Unknown_arity_code_pointer)
                   = false).
      { destruct (is_local (Field_call_witness Unknown_arity_code_pointer))
          eqn:El; [ | reflexivity ].
        destruct (Hslots _ El) as [(s & Hs) | (s & Hs)]; discriminate Hs. }
      apply (has_usage_any _ _ _ Hcl).
      exact (any_usage_constructor _ _ _ Hcl _ _ _ Ex Hin1 Hl).
    - destruct Hx as [Hx | Hx];
        [ | change (mem_node x (t_any_usage T) = false) in Ex;
            rewrite Hx in Ex; discriminate Ex ].
      apply (has_usage_alias _ _ _ Hcl apply_node w Hap).
      exact (alias_constructor_usage _ _ _ Hcl _ _ _ _ _ Hin1 Hx Ex Hacc). }
  exact (FlambdaReaperCallingConventionsSpec.cc_code_id_unknown_arity _ _ _ _
           Hcc _ _ _ Hin1 Hwu Hin2).
Qed.

Theorem read_link_of_tables : read_link_of_tables_statement.
Proof.
  intros flag is_local u e T cc up r F1 Hfrag Hc Hcc Hwp Hok Hcalls.
  unfold read_link. apply forallb_forall. intros ap Hap. cbv beta.
  destruct (ap_callee ap) as [f | s | c] eqn:Ecallee; try reflexivity.
  destruct (ap_call_kind ap) eqn:Ekind; try reflexivity.
  cbv iota.
  destruct (mem_node (Node_variable f) (nodes_of_facts F1)) eqn:En;
    [ cbn [negb orb] | reflexivity ].
  destruct (Hcalls ap f Hap Ecallee Ekind En) as (Hlive & Hna).
  assert (Hren : renamed r (Node_variable f) = Node_variable f).
  { apply (renamed_variable r e f Hok).
    apply (proj1 calls_callee_variables e ap Hap f).
    rewrite Ecallee. left. reflexivity. }
  pose proof (live_callee_used flag is_local u e T ap f Hfrag Hc Hlive
                Ecallee Ekind) as Huse.
  rewrite Hren, RSP.node_eqb_refl. cbn [andb].
  apply forallb_forall. intros [id md] Hid. cbv beta iota.
  destruct (up id && flow_reach2 (traverse_unit flag u e)
                       (poisoned_tables (traverse_unit flag u e) T) false f id)
    eqn:E; [ | reflexivity ].
  apply andb_prop in E as [_ Hreach]. cbn [negb orb].
  destruct (poisoned_unknown_source _ T f id Hwp Huse Hna Hreach)
    as (a & Hsrc & Hunk).
  exact (FlambdaReaperUnboxingRefinesClosuresLinkProofs.unknown_source_in_table
           flag is_local u e T cc ap f a id Hfrag Hc Hcc Hlive Ecallee Ekind
           Hsrc Hna Hunk).
Qed.

Theorem read_tables_upx_link : read_tables_upx_link_statement.
Proof.
  intros flag is_local u e T T1 cc up r F1 Hfrag Hc Hlr Hcc Hwp Hl Hok Hw
    Hcalls.
  exact (read_link_upx_link is_local r F1 _ T T1 e up cc Hl Hw Hc Hlr Hok
           (read_link_of_tables flag is_local u e T cc up r F1 Hfrag Hc Hcc
              Hwp Hok Hcalls)).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Ltac link_of_read :=
  match goal with
  | Hl : least_solution ?is_local ?F1 ?T1,
    Hw : analysis_within_read ?is_local ?r ?F1 ?F ?T = true,
    Hc : check_closed ?is_local ?F ?T = true,
    Hlr : check_local_reads_used ?is_local ?F ?T = true,
    Hok : renaming_ok ?r ?e = true,
    Hrl : read_link ?up ?cc ?r ?F ?T ?F1 ?e = true |- _ =>
    pose proof (read_link_upx_link is_local r F1 F T T1 e up cc Hl Hw Hc
                  Hlr Hok Hrl)
  end.

Theorem rebuild_repr_upx_read_refines_cc :
  rebuild_repr_upx_read_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_refines_cc
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_read_observably :
  rebuild_repr_upx_read_observably_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_observably
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_read_local :
  rebuild_repr_upx_read_local_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_local
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_read_with_types_refines_cc :
  rebuild_repr_upx_read_with_types_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_with_types_refines_cc
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_read_with_types_local :
  rebuild_repr_upx_read_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_with_types_local
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_read_with_types_observably :
  rebuild_repr_upx_read_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_with_types_observably
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

(* ======================================================================== *)
(* The examples                                                             *)
(* ======================================================================== *)

Theorem read_link_example : read_link_example_statement.
Proof.
  unfold read_link_example_statement. cbv zeta. split.
  - apply (FlambdaReaperLeastProofs.compute_least_sound _ _ 40).
    vm_compute. reflexivity.
  - repeat match goal with |- _ ∧ _ => split end;
      vm_compute; reflexivity.
Qed.

Theorem read_link_dead_call_example :
  read_link_dead_call_example_statement.
Proof.
  unfold read_link_dead_call_example_statement. cbv zeta.
  repeat match goal with |- _ ∧ _ => split end; vm_compute; reflexivity.
Qed.

Section AnySourceCallee.

Local Open Scope positive_scope.

Local Abbreviation e := AnySourceCalleeExample.unit_expr.
Local Abbreviation F := AnySourceCalleeExample.facts.
Local Abbreviation T := AnySourceCalleeExample.tables.
Local Abbreviation F1 := AnySourceCalleeExample.facts1.
Local Abbreviation T1 := AnySourceCalleeExample.tables1.

Lemma any_call_16 :
  AnySourceCalleeExample.call_16 ∈ FlambdaReaperFixFailsSpec.calls_of e.
Proof. vm_compute. left. reflexivity. Qed.

Lemma any_md_54 :
  (54, make_code_metadata [Singleton Value] [Singleton Value])
    ∈ bound_code_metadata e.
Proof. vm_compute. left. reflexivity. Qed.

Lemma any_reach_54 : flow_reach2 F1 T1 false 16 54 = true.
Proof. vm_compute. reflexivity. Qed.

Lemma any_source_16 : mem_node (Node_variable 16) (t_any_source T) = true.
Proof. vm_compute. reflexivity. Qed.

End AnySourceCallee.

Theorem read_any_source_callee_example :
  read_any_source_callee_example_statement.
Proof.
  unfold read_any_source_callee_example_statement. cbv zeta. split.
  - intros H.
    destruct (H AnySourceCalleeExample.call_16 16%positive 54%positive _
                any_call_16 eq_refl eq_refl any_md_54 eq_refl any_reach_54)
      as (_ & Hna & _).
    rewrite any_source_16 in Hna. discriminate Hna.
  - split; [ | split ].
    + apply (FlambdaReaperLeastProofs.compute_least_sound _ _ 40).
      vm_compute. reflexivity.
    + apply (FlambdaReaperLeastProofs.compute_least_sound _ _ 40).
      vm_compute. reflexivity.
    + repeat match goal with |- _ ∧ _ => split end; vm_compute;
        reflexivity.
Qed.
